import os
import time
import cv2
import torch
import numpy as np
from ultralytics import YOLO

WEIGHTS_PATH = r"D:\Pothik_Project\runs\pothik_cls_baseline\weights\best.pt"
VAL_DIR = r"D:\Pothik_Project\dataset_split\val"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load_val_tensors(val_dir, repeats=10):
    paths = []
    for cls_name in sorted(os.listdir(val_dir)):
        cdir = os.path.join(val_dir, cls_name)
        if os.path.isdir(cdir):
            for f in sorted(os.listdir(cdir)):
                if os.path.splitext(f)[1].lower() in VALID_EXTS:
                    paths.append(os.path.join(cdir, f))

    tensors = []
    for p in paths * repeats:
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(rgb).permute(2, 0, 1)
        tensors.append(t)
    return torch.stack(tensors, dim=0)  # [N, 3, 224, 224]

def run_bench(device_str="cpu", batch_size=16, repeats=10):
    device = torch.device(device_str)
    yolo_model = YOLO(WEIGHTS_PATH)
    model = yolo_model.model.model.to(device)
    model.eval()

    activations = {}
    gradients = {}
    target_layer = model[8]

    def fwd_hook(m, inp, out):
        activations["feat"] = out

    def bwd_hook(m, gin, gout):
        gradients["grad"] = gout[0]

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    all_x = load_val_tensors(VAL_DIR, repeats=repeats)
    n_total = all_x.shape[0]

    # Warmup
    warm_x = all_x[:min(batch_size, n_total)].to(device)
    warm_x.requires_grad_(True)
    out = model(warm_x)
    logits = out[0] if isinstance(out, (tuple, list)) else out
    logits.sum().backward()
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for i in range(0, n_total, batch_size):
        bx = all_x[i:i + batch_size].to(device)
        bx.requires_grad_(True)
        model.zero_grad()
        out = model(bx)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        top_cls = logits.argmax(dim=1)
        selected = logits.gather(1, top_cls.unsqueeze(1)).sum()
        selected.backward()

        weights = gradients["grad"].mean(dim=(2, 3), keepdim=True)
        _ = torch.relu((weights * activations["feat"]).sum(dim=1, keepdim=True))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    h1.remove()
    h2.remove()

    fps = n_total / elapsed
    print(f"Device={device_str} | Batch={batch_size} | Frames={n_total} | Time={elapsed:.4f}s | FPS={fps:.2f}")

if __name__ == "__main__":
    run_bench(device_str="cpu", batch_size=16, repeats=10)
    if torch.cuda.is_available():
        run_bench(device_str="cuda", batch_size=16, repeats=10)
    else:
        print("CUDA not available on this machine (CPU only).")