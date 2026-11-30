import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO

WEIGHTS_PATH = r"D:\Pothik_Project\runs\pothik_cls_baseline\weights\best.pt"
VAL_DIR = r"D:\Pothik_Project\dataset_split\val"
OUT_DIR = r"D:\Pothik_Project\runs\pothik_cls_baseline\gradcam"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

class GradCAM:
    def __init__(self, torch_model, target_layer):
        self.model = torch_model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)
        logits = output[0] if isinstance(output, (tuple, list)) else output

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[:, class_idx].sum()
        score.backward()

        # weights: [1, C, 1, 1]
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam, class_idx

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    yolo_model = YOLO(WEIGHTS_PATH)
    torch_model = yolo_model.model.model
    torch_model.eval()

    # YOLOv8-cls ব্যাকবোনের শেষ কনভল্যুশনাল/C2f ব্লক (index 8)
    target_layer = torch_model[8]
    cam_extractor = GradCAM(torch_model, target_layer)

    class_names = sorted(os.listdir(VAL_DIR))
    for cls_name in class_names:
        cls_dir = os.path.join(VAL_DIR, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        imgs = [
            f for f in sorted(os.listdir(cls_dir))
            if os.path.splitext(f)[1].lower() in VALID_EXTS
        ]
        if not imgs:
            continue

        img_path = os.path.join(cls_dir, imgs[0])
        orig_bgr = cv2.imread(img_path)
        resized_bgr = cv2.resize(orig_bgr, (224, 224))
        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        tensor.requires_grad_(True)

        heatmap_norm, pred_idx = cam_extractor.generate(tensor)
        heatmap_u8 = np.uint8(255 * cv2.resize(heatmap_norm, (224, 224)))
        heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(resized_bgr, 0.55, heatmap_color, 0.45, 0)

        panel = np.hstack([resized_bgr, heatmap_color, overlay])
        pred_name = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
        out_name = f"{cls_name}_pred_{pred_name}.png"
        cv2.imwrite(os.path.join(OUT_DIR, out_name), panel)
        print(f"Saved: {out_name}")

if __name__ == "__main__":
    main()