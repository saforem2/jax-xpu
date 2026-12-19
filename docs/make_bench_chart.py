"""Render docs/assets/collectives-vs-torch.svg from the 2026-12-12 measurements.

Data source: README.md "Inter-node collectives" table, job 12487568 (2 nodes x
12 PVC tiles, 1 rank/node, f32). Re-run: python3 docs/make_bench_chart.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sizes_kib = [4, 64, 1024, 16384, 65536]  # 4KiB..64MiB
labels = ["4 KiB", "64 KiB", "1 MiB", "16 MiB", "64 MiB"]

# (torch ms, jax ms, torch GB/s, jax GB/s) per size
DATA = {
    "allreduce": [(0.153, 8.019, 0.027, 0.001), (0.143, 7.799, 0.459, 0.008),
                  (0.376, 8.384, 2.792, 0.125), (1.528, 20.038, 10.983, 0.837), (4.369, 62.720, 15.360, 1.070)],
    "allgather": [(0.351, 7.768, 0.012, 0.001), (0.226, 7.859, 0.290, 0.008),
                  (0.240, 8.714, 4.362, 0.120), (1.298, 29.788, 12.929, 0.563), (5.333, 88.923, 12.583, 0.755)],
    "bcast":     [(0.140, 15.418, 0.029, 0.000), (0.118, 16.135, 0.556, 0.004),
                  (0.171, 16.712, 6.148, 0.063), (1.427, 20.320, 11.757, 0.826), (5.357, 49.447, 12.528, 1.357)],
    "reduce_scatter": [(0.204, math.nan, 0.010, math.nan), (0.125, math.nan, 0.262, math.nan),
                       (0.315, math.nan, 1.667, math.nan), (0.713, math.nan, 11.764, math.nan),
                       (2.472, math.nan, 13.571, math.nan)],
}

fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.9), sharey=False, layout="constrained", dpi=120)
fig.suptitle("Inter-node collectives, 2 nodes × 12 PVC tiles, f32 (job 12487568)", fontsize=11)
for ax, (name, rows) in zip(axes, DATA.items()):
    x = range(len(sizes_kib))
    torch_ms = [r[0] for r in rows]
    jax_ms = [r[1] for r in rows]
    ax.bar([i - 0.21 for i in x], torch_ms, width=0.38, label="torch xccl", color="#2e6f9e")
    ax.bar([i + 0.21 for i in x], [0 if math.isnan(v) else v for v in jax_ms], width=0.38,
           label="jax/mpi4jax", color="#c25e3a")
    ax.set_yscale("log")
    ax.set_ylabel("mean latency (ms, log)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_title(name)
    ax.grid(axis="y", which="both", alpha=0.3, linewidth=0.5)
    ax.set_ylim(bottom=0.05)
axes[0].legend(loc="upper left", frameon=False)
fig.supxlabel("message size per rank")
out = Path(__file__).with_name("assets") / "collectives-vs-torch.svg"
out.parent.mkdir(exist_ok=True)
fig.savefig(out)
print(out)
