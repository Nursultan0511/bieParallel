import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 13

df = pd.read_csv("results.csv")
df["correct"] = df["correct"].astype(bool)

if not df["correct"].all():
    bad = df.loc[~df["correct"], ["method", "n"]]
    raise SystemExit(f"Sort validation failed:\n{bad}")

methods = ["Sequential", "StdThread", "OpenMP", "CUDA"]
colors = {
    "Sequential": "#2E86AB",
    "StdThread": "#F18F01",
    "OpenMP": "#A23B72",
    "CUDA": "#C73E1D",
}

sizes = sorted(df["n"].unique())
present_methods = [m for m in methods if m in set(df["method"])]
pivot_total = df.pivot(index="n", columns="method", values="total_ms").reindex(sizes)
pivot_exec = df.pivot(index="n", columns="method", values="execution_ms").reindex(sizes)
pivot_speedup = df.pivot(index="n", columns="method", values="speedup").reindex(sizes)

os.makedirs("figures", exist_ok=True)


def size_labels(values):
    return [f"{v:,}" for v in values]


# 1. Нийт хугацаа: CPU-д exec, CUDA-д transfer + exec нийлбэр.
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(sizes))
width = 0.8 / len(present_methods)

for i, method in enumerate(present_methods):
    offset = (i - (len(present_methods) - 1) / 2) * width
    ax.bar(
        x + offset,
        pivot_total[method],
        width,
        label=method,
        color=colors[method],
    )

ax.set_yscale("log")
ax.set_xlabel("Data size (elements)")
ax.set_ylabel("Total time (ms, log scale)")
ax.set_title("Heap sort нийт хугацааны харьцуулалт")
ax.set_xticks(x)
ax.set_xticklabels(size_labels(sizes))
ax.grid(True, axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("figures/execution_times.png", dpi=160)
plt.close(fig)


# 2. SpeedUp: Sequential-тай харьцуулсан нийт хугацааны хурд.
fig, ax = plt.subplots(figsize=(10, 6))

for method in [m for m in present_methods if m != "Sequential"]:
    ax.plot(
        sizes,
        pivot_speedup[method],
        marker="o",
        linewidth=2,
        markersize=6,
        label=method,
        color=colors[method],
    )

ax.axhline(y=1, color="#555555", linestyle="--", linewidth=1, label="Sequential baseline")
ax.set_xscale("log")
ax.set_xlabel("Data size (elements)")
ax.set_ylabel("SpeedUp (Sequential / method total)")
ax.set_title("SpeedUp харьцуулалт")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("figures/speedup_results.png", dpi=160)
plt.close(fig)


# 3. Execution-only хугацаа: CUDA дээр transfer-ийг хассан kernel + CPU merge.
fig, ax = plt.subplots(figsize=(12, 6))

for i, method in enumerate(present_methods):
    offset = (i - (len(present_methods) - 1) / 2) * width
    ax.bar(
        x + offset,
        pivot_exec[method],
        width,
        label=method,
        color=colors[method],
    )

ax.set_yscale("log")
ax.set_xlabel("Data size (elements)")
ax.set_ylabel("Execution time only (ms, log scale)")
ax.set_title("Execution time буюу бодит эрэмдэх хугацаа")
ax.set_xticks(x)
ax.set_xticklabels(size_labels(sizes))
ax.grid(True, axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("figures/execution_only.png", dpi=160)
plt.close(fig)


# 4. CUDA data transfer breakdown.
if "CUDA" in present_methods:
    cuda = df[df["method"] == "CUDA"].sort_values("n")
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(cuda))

    ax.bar(x, cuda["transfer_to_ms"], label="Host -> Device", color="#3498DB")
    ax.bar(
        x,
        cuda["execution_ms"],
        bottom=cuda["transfer_to_ms"],
        label="Kernel + CPU merge",
        color="#E74C3C",
    )
    ax.bar(
        x,
        cuda["transfer_from_ms"],
        bottom=cuda["transfer_to_ms"] + cuda["execution_ms"],
        label="Device -> Host",
        color="#2ECC71",
    )

    ax.set_xlabel("Data size (elements)")
    ax.set_ylabel("Time (ms)")
    ax.set_title("CUDA data transfer ба execution breakdown")
    ax.set_xticks(x)
    ax.set_xticklabels(size_labels(cuda["n"]))
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/cuda_transfer_times.png", dpi=160)
    plt.close(fig)


print("Generated:")
print("  figures/execution_times.png")
print("  figures/speedup_results.png")
print("  figures/execution_only.png")
if "CUDA" in present_methods:
    print("  figures/cuda_transfer_times.png")
