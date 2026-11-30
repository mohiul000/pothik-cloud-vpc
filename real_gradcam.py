import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO


WEIGHTS_PATH = r"D:\Pothik_Project\runs\pothik_cls_baseline\weights\best.pt"
DATA_DIR = r"D:\Pothik_Project\dataset_split"
OUT_DIR = r"D:\Pothik_Project\gradcam_real_out"


def find_target_conv_layer(pytorch_model):
    last_conv = None
    for module in pytorch_model.modules():
        if isinstance(module, torch.nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise RuntimeError("No Conv2d layer found in model.")
    return last_conv


def compute_gradcam(pytorch_model, target_layer, img_bgr, imgsz=224, device="cpu"):
    activations = []
    gradients = []

    def forward_hook(module, inp, out):
        activations.append(out.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    try:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(img_rgb, (imgsz, imgsz))
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0).to(device)
        tensor.requires_grad_(True)

        pytorch_model.zero_grad()
        logits = pytorch_model(tensor)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        pred_idx = int(torch.argmax(logits, dim=1).item())
        score = logits[0, pred_idx]
        score.backward()

        acts = activations[0][0]
        grads = gradients[0][0]

        weights = torch.mean(grads, dim=(1, 2))
        cam = torch.zeros(acts.shape[1:], dtype=torch.float32, device=device)

        for c, w in enumerate(weights):
            cam += w * acts[c]

        cam = torch.relu(cam)
        cam = cam.cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        else:
            cam = np.zeros_like(cam)

        cam_resized = cv2.resize(cam, (imgsz, imgsz))
        heatmap_u8 = np.uint8(255 * cam_resized)
        heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(resized, 0.58, heatmap_rgb, 0.42, 0)
        return resized, overlay, pred_idx
    finally:
        fh.remove()
        bh.remove()


def pick_sample_image(class_name):
    candidate_dirs = [
        os.path.join(DATA_DIR, "val", class_name),
        os.path.join(DATA_DIR, "train", class_name),
        os.path.join(DATA_DIR, class_name),
    ]
    for folder in candidate_dirs:
        if os.path.isdir(folder):
            files = sorted([
                f for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
            if files:
                return os.path.join(folder, files[0])
    return None


def main():
    if not os.path.isfile(WEIGHTS_PATH):
        raise FileNotFoundError(f"Weights file not found: {WEIGHTS_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    yolo = YOLO(WEIGHTS_PATH)
    pt_model = yolo.model.to(device)
    pt_model.eval()

    target_layer = find_target_conv_layer(pt_model)
    class_names = yolo.names

    ordered_classes = [
        ("level_0_dry", "Level 0: Dry"),
        ("level_1_wet", "Level 1: Wet"),
        ("level_2_ankel_water", "Level 2: Ankle"),
        ("level_3_wheel_high_water", "Level 3: Wheel+"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.8), dpi=300)
    axes = axes.flatten()

    for idx, (cls_key, short_title) in enumerate(ordered_classes):
        img_path = pick_sample_image(cls_key)
        ax = axes[idx]
        if img_path is None:
            ax.text(0.5, 0.5, f"Missing:\n{cls_key}", ha="center", va="center")
            ax.axis("off")
            continue

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            ax.text(0.5, 0.5, f"Unreadable:\n{cls_key}", ha="center", va="center")
            ax.axis("off")
            continue

        _, overlay_rgb, pred_idx = compute_gradcam(
            pt_model, target_layer, img_bgr, imgsz=224, device=device
        )
        pred_label = class_names.get(pred_idx, str(pred_idx))

        out_file = os.path.join(OUT_DIR, f"{cls_key}_gradcam.png")
        cv2.imwrite(out_file, cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))

        ax.imshow(overlay_rgb)
        ax.set_title(f"{short_title} (Pred: {pred_label})", fontsize=8.5, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    grid_path = os.path.join(OUT_DIR, "gradcam_4class_grid.png")
    plt.savefig(grid_path, dpi=300, bbox_inches="tight")
    print("Saved:", grid_path)


if __name__ == "__main__":
    main()
