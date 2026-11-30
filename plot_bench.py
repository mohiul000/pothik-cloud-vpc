import matplotlib.pyplot as plt
import numpy as np

configs = [
    "Seq (1T)",
    "OMP (4T)",
    "OMP (8T)",
    "MPI+OMP\n(2x4)",
    "MPI+OMP\n(2x8)",
]
times = [7.6374, 2.4567, 2.1348, 2.0763, 2.0018]
workers = [1, 4, 8, 8, 16]

t_seq = times[0]
speedup = [t_seq / t for t in times]
efficiency = [(s / w) * 100 for s, w in zip(speedup, workers)]

x = np.arange(len(configs))
width = 0.36

fig, ax1 = plt.subplots(figsize=(7.5, 4.2), dpi=300)

bars = ax1.bar(x - width/2, speedup, width, label="Measured Speedup ($S_p$)", color="#2563EB")
ax1.plot(x, speedup, marker="o", linestyle="--", color="#1E3A8A", linewidth=1.3)
ax1.set_ylabel("Speedup ($S_p = T_s / T_p$)", color="#1E3A8A", fontsize=10)
ax1.set_xticks(x)
ax1.set_xticklabels(configs, fontsize=9)
ax1.set_ylim(0, max(speedup) + 1.5)
ax1.grid(axis="y", linestyle=":", alpha=0.6)

ax2 = ax1.twinx()
eff_bars = ax2.bar(x + width/2, efficiency, width, label="Parallel Efficiency (%)", color="#10B981", alpha=0.85)
ax2.set_ylabel("Parallel Efficiency ($E_p$, %)", color="#047857", fontsize=10)
ax2.set_ylim(0, 115)

for b in bars:
    h = b.get_height()
    ax1.text(b.get_x() + b.get_width()/2, h + 0.12, f"{h:.2f}x", ha="center", va="bottom", fontsize=8)

for b in eff_bars:
    h = b.get_height()
    ax2.text(b.get_x() + b.get_width()/2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

plt.title("Frame Deduplication Scaling (239 Frames)", fontsize=11, pad=12)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

plt.tight_layout()
plt.savefig("speedup_plot.png", dpi=300)
print("Saved speedup_plot.png")