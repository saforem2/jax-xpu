"""Render docs/assets/collectives-vs-torch.svg from the 2026-12-12 measurements.

Data source: README.md "Inter-node collectives" table, job 12487568 (2 nodes x
12 PVC tiles, 1 rank/node, f32). Re-run: python3 docs/make_bench_chart.py

House style: the ambivalent mplstyle + Iosevka25, matching the torchtitan
charts (see torchtitan/experiments/ezpz/{utils/plot_style.py,utils/eval_svg_theme.py}).
The SVG is post-processed by `docs/ambivalent_svg_theme.py` to add a light/dark
(`prefers-color-scheme`) stylesheet, an a11y role/title/desc, and a canvas rect.
Regenerating overwrites the themed SVG; do not hand-edit it.
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

import ambivalent_svg_theme  # noqa: E402  (local, stdlib-only)

# --- house style: ambivalent + Iosevka25 ------------------------------------
_spec_style = None
try:
    from importlib import util as _ilu

    _spec = _ilu.find_spec("ambivalent")
    if _spec and _spec.submodule_search_locations:
        for loc in _spec.submodule_search_locations:
            cand = Path(loc) / "stylefiles" / "ambivalent.mplstyle"
            if cand.is_file():
                _spec_style = str(cand)
                break
except Exception:
    _spec_style = None
if _spec_style is None:
    raise SystemExit(
        "ambivalent stylesheet not found; install it: pip install ambivalent"
    )
plt.style.use(_spec_style)
plt.rcParams["font.family"] = ["Iosevka25", "Iosevka", "DejaVu Sans Mono", "monospace"]
plt.rcParams["svg.fonttype"] = "none"  # keep <text> elements so the dark-mode CSS can recolor them

sizes_kib = [4, 64, 1024, 16384, 65536]  # 4KiB..64MiB
labels = ["4 KiB", "64 KiB", "1 MiB", "16 MiB", "64 MiB"]

# (torch ms, jax ms) per size; jax has no reduce_scatter in this build
DATA = {
    "allreduce": [(0.153, 8.019), (0.143, 7.799), (0.376, 8.384), (1.528, 20.038), (4.369, 62.720)],
    "allgather": [(0.351, 7.768), (0.226, 7.859), (0.240, 8.714), (1.298, 29.788), (5.333, 88.923)],
    "bcast":     [(0.140, 15.418), (0.118, 16.135), (0.171, 16.712), (1.427, 20.320), (5.357, 49.447)],
    "reduce_scatter": [(0.204, math.nan), (0.125, math.nan), (0.315, math.nan), (0.713, math.nan), (2.472, math.nan)],
}

# Light-mode colors from the PILOT_COLORS map in ambivalent_svg_theme.py; the
# theme pass rewrites them to dark-mode values under prefers-color-scheme.
TORCH = ambivalent_svg_theme.PILOT_COLORS["#4c78a8"][0]   # #0068fe
JAX = ambivalent_svg_theme.PILOT_COLORS["#f58518"][0]      # #ff1744

fig, axes = plt.subplots(1, 4, figsize=(12.4, 4.4), sharey=False, layout="constrained")
fig.suptitle("Inter-node collectives (job 12487568)", fontsize=13)
for ax, (name, rows) in zip(axes, DATA.items()):
    x = range(len(sizes_kib))
    torch_ms = [r[0] for r in rows]
    jax_ms = [r[1] for r in rows]
    ax.bar([i - 0.21 for i in x], torch_ms, width=0.38, label="torch xccl", color=TORCH)
    ax.bar([i + 0.21 for i in x], [0 if math.isnan(v) else v for v in jax_ms],
           width=0.38, label="jax/mpi4jax", color=JAX)
    ax.set_yscale("log")
    ax.set_ylabel("mean latency (ms, log)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_title(name, fontsize=12)
    ax.set_ylim(bottom=0.05)
axes[0].legend(loc="upper left", frameon=False)
fig.supxlabel("message size per rank (2 nodes × 12 PVC tiles, f32)", fontsize=10)

out = Path(__file__).with_name("assets") / "collectives-vs-torch.svg"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, transparent=True)
ambivalent_svg_theme.theme_svg(
    out,
    ambivalent_svg_theme.PILOT_COLORS,
    title="Inter-node collectives: torch/xccl vs jax/mpi4jax",
    description=(
        "Grouped bar chart of collective latency on 2 nodes of 12 PVC tiles, f32, "
        "log scale: allreduce, allgather, bcast, reduce_scatter at 4 KiB to 64 MiB. "
        "torch/xccl is faster in every case; jax/mpi4jax lacks reduce_scatter."
    ),
)
print(out)
