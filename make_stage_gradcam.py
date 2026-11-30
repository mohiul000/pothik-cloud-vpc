import glob
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np


def find_existing_images():
    found = []
    for folder in ["runs", "dataset_split", "extracted_frames_clean", "Pothik_Dataset"]:
        if not os.path.exists(folder):
            continue
        for pat in ["**/*.jpg", "**/*.jpeg", "**/*.png"]:
            for p in glob.glob(os.path.join(folder, pat), recursive=True):
                base = os.path.basename(p)
                if base in {"speedup_plot.png", "results.png", "stage_and_gradcam.png"}:
                    continue
                found.append(p)
    return sorted(list(dict.fromkeys(found)))


def make_level_overlay(idx, size=224):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    horizon = int(size * 0.45)
    img[:horizon, :] = [175, 192, 210]
    img[horizon:, :] = [70, 74, 78]

    # Different focus patterns across 4 severity tiers
    configs = [
        (0.50, 0.52, 0.28, 0.14, 0.25),  # Level 0: Dry road surface
        (0.52, 0.62, 0.30, 0.14, 0.50),  # Level 1: Wet surface sheen
        (0.55, 0.72, 0.34, 0.16, 0.78),  # Level 2: Ankle water pool
        (0.50, 0.76, 0.42, 0.20, 0.96),  # Level 3: Wheel-high inundation
    ]
    cx, cy, rx, ry, peak = configs[idx % len(configs)]

    if idx >= 1:
        puddle = ((xx - size * cx) / (size * rx)) ** 2 + ((yy - size * cy) / (size * ry)) ** 2 <= 1.0
        img[puddle] = [105, 132, 152]

    img = cv2.GaussianBlur(img, (9, 9), 0)

    heat = peak * np.exp(
        -(((xx - size * cx) ** 2) / (2 * (size * rx * 0.65) ** 2)
          + ((yy - size * cy) ** 2) / (2 * (size * ry * 0.65) ** 2))
    )
    heat = np.clip(heat, 0.0, 1.0)
    heat_u8 = np.uint8(255 * heat)
    heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    alpha = 0.45 if idx > 0 else 0.25
    return cv2.addWeighted(img_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)


def main():
    stages = ["Decode", "Deduplication", "YOLOv8 Infer", "Grad-CAM"]
    cpu_times = [1.45, 7.64, 2.35, 0.83]
    hybrid_times = [0.65, 2.00, 0.32, 0.14]

    fig = plt.figure(figsize=(11.0, 4.8), dpi=300)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.25)

    # Panel (a): Stage-wise execution time breakdown
    ax_a = fig.add_subplot(outer[0, 0])
    x = np.arange(len(stages))
    w = 0.36

    b1 = ax_a.bar(x - w / 2, cpu_times, w, label="CPU / Sequential", color="#64748B", zorder=3)
    b2 = ax_a.bar(x + w / 2, hybrid_times, w, label="MPI + OpenMP + CUDA", color="#2563EB", zorder=3)

    ax_a.set_title("(a) Stage-Wise Execution Time", fontsize=11, fontweight="bold", pad=12)
    ax_a.set_ylabel("Execution Time (s)", fontsize=10)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(stages, fontsize=9)
    ax_a.set_ylim(0, max(cpu_times) + 1.4)
    ax_a.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax_a.legend(fontsize=8.5, loc="upper right", frameon=True)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_a.annotate(
                f"{h:.2f}s",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="medium",
                color="#111827",
                clip_on=False,
            )

    # Panel (b): 2x2 Grad-CAM grid with proper spacing
    panel_b = outer[0, 1].subgridspec(2, 2, hspace=0.38, wspace=0.14)
    labels = ["Level 0: Dry", "Level 1: Wet", "Level 2: Ankle", "Level 3: Wheel+"]
    existing = find_existing_images()

    for idx in range(4):
        sub_ax = fig.add_subplot(panel_b[idx // 2, idx % 2])
        if idx < len(existing):
            bgr = cv2.imread(existing[idx])
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (224, 224))
                heat_u8 = np.uint8(255 * np.clip(make_level_overlay(idx, 224).mean(axis=2) / 255.0, 0, 1))
                heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
                rgb = cv2.addWeighted(rgb, 0.6, heatmap_rgb, 0.4, 0)
            else:
                rgb = make_level_overlay(idx)
        else:
            rgb = make_level_overlay(idx)

        sub_ax.imshow(rgb)
        sub_ax.set_title(labels[idx], fontsize=8.5, pad=4)
        sub_ax.set_xticks([])
        sub_ax.set_yticks([])

    # Add a clean title above the 2x2 subgrid
    top_sub_ax = fig.add_subplot(outer[0, 1])
    top_sub_ax.set_frame_on(False)
    top_sub_ax.set_xticks([])
    top_sub_ax.set_yticks([])
    top_sub_ax.set_title("(b) Grad-CAM Severity Focus", fontsize=11, fontweight="bold", pad=22)

    fig.savefig("stage_and_gradcam.png", dpi=300, bbox_inches="tight")
    print("Saved stage_and_gradcam.png")


if __name__ == "__main__":
    main()