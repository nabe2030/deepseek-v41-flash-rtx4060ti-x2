"""Draw the five figures in ../figures from the numbers in the report."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 12
OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
C1, C2, C3, C4 = "#4C78A8", "#F58518", "#9D9D9D", "#54A24B"

def finish(ax, fig, name):
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)

def labels(ax, bars, fmt="{:.2f}", dy=0.4):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy,
                fmt.format(b.get_height()), ha="center", va="bottom", fontsize=11)

# 1. decode speed by quant, 1 GPU vs TP2
q = ["IQ2_XXS\n(2-bit)", "IQ1_M\n(1-bit)", "Maya-XS\n(1.6-bit)"]
one, tp2 = [14.25, 16.40, 15.15], [20.30, 23.25, 22.95]
fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(3); w = 0.36
b1 = ax.bar(x - w/2, one, w, color=C3, label="1 GPU")
b2 = ax.bar(x + w/2, tp2, w, color=C1, label="2 GPUs (TP2)")
labels(ax, b1); labels(ax, b2)
ax.set_xticks(x); ax.set_xticklabels(q)
ax.set_ylabel("Decode speed (tokens/s)"); ax.set_ylim(0, 28)
ax.set_title("Decode speed by quantization (4K prompt, after warm-up)")
ax.legend(loc="upper left", frameon=False)
finish(ax, fig, "fig1_speed_by_quant.png")

# 2. --mmap-experts on vs auto
fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(2); w = 0.26
ba = ax.bar(x - w, [8.65, 10.05], w, color=C2, label="AtomicChat equivalent (--mmap-experts on)")
bo = ax.bar([0], [8.40], w, color="#E8B27A", label="Project Maya + on")
bu = ax.bar(x + w, [13.35, 14.95], w, color=C1, label="Project Maya + auto (default)")
ax.text(1, 0.4, "(not\nmeasured)", ha="center", va="bottom", fontsize=9, color="#666")
for bs in (ba, bo, bu): labels(ax, bs, dy=0.3)
ax.set_xticks(x); ax.set_xticklabels(["IQ2_XXS", "IQ1_M"])
ax.set_ylabel("Decode speed (tokens/s)"); ax.set_ylim(0, 20)
ax.set_title("--mmap-experts on vs auto (1 GPU, DSpark on, 4K prompt)")
ax.legend(loc="upper left", frameon=False, fontsize=10)
finish(ax, fig, "fig2_mmap_on_auto.png")

# 3. two-GPU modes
modes = ["llama.cpp\n2 GPUs (ref.)", "Maya\n1 GPU", "Helper", "Layer split", "TP2"]
v = [14.57, 16.40, 17.65, 20.65, 22.90]
fig, ax = plt.subplots(figsize=(8, 4.6))
bs = ax.bar(modes, v, color=[C3, C3, C2, C4, C1], width=0.6)
labels(ax, bs, dy=0.3)
ax.set_ylabel("Decode speed (tokens/s)"); ax.set_ylim(0, 27)
ax.set_title("Two-GPU modes (IQ1_M, DSpark off, 4K prompt)")
finish(ax, fig, "fig3_2gpu_modes.png")

# 4. context length vs time to first token
ctx = [31, 127, 255, 509, 1041]; ttft = [32/60, 2.0, 4.3, 10.1, 28.0]
lab = ["32 s", "2.0 min", "4.3 min", "10.1 min", "28.0 min"]
off = [(0, 10), (0, 12), (8, -6), (-10, 10), (-12, 6)]
ha = ["center", "center", "left", "right", "right"]
va = ["bottom", "bottom", "top", "bottom", "bottom"]
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(ctx, ttft, marker="o", color=C1, lw=2)
for c, t, l, o, h, vv in zip(ctx, ttft, lab, off, ha, va):
    ax.annotate(l, (c, t), textcoords="offset points", xytext=o, ha=h, va=vv, fontsize=11)
ax.axvspan(0, 262, color=C1, alpha=0.08)
ax.text(135, 24, "Daily-use range\n(up to 256K)", ha="center", fontsize=11, color=C1)
ax.set_xlabel("Prompt length (K tokens)"); ax.set_ylabel("Time to first token (min)")
ax.set_xlim(0, 1100); ax.set_ylim(0, 31)
ax.set_title("Wait when the prompt cache misses (Maya-XS, 2 GPUs)")
finish(ax, fig, "fig4_ctx_ttft.png")

# 5. Aider Polyglot, same 6 exercises
cfg = ["DeepSeek 1017\nStrata\nno thinking (ref.)",
       "Maya-XS\nthinking\nrefusal dir. on, T=0",
       "Maya-XS\nno thinking\nrefusal dir. on, T=0",
       "Maya-XS\nno thinking\nrefusal dir. off, T=0",
       "Maya-XS\nno thinking\nrefusal dir. off, T=1.0"]
total, mx = [27.4, 65.3, 43.6, 42.0, 45.4], [7.3, 16.4, 24.7, 26.3, 20.6]
fig, ax = plt.subplots(figsize=(10, 5)); x = np.arange(5); w = 0.36
b1 = ax.bar(x - w/2, total, w, color=C1, label="Total for 6 exercises")
b2 = ax.bar(x + w/2, mx, w, color=C2, label="Slowest single exercise")
labels(ax, b1, "{:.1f}", 0.8); labels(ax, b2, "{:.1f}", 0.8)
ax.set_xticks(x); ax.set_xticklabels(cfg, fontsize=10)
ax.set_ylabel("Time (min)"); ax.set_ylim(0, 78)
ax.set_title("Aider Polyglot: time for the same 6 exercises")
ax.legend(loc="upper right", frameon=False)
finish(ax, fig, "fig5_aider6_time.png")
