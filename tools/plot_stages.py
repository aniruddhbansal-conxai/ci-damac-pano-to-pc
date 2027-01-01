"""Plot tools/stage_compare.py output: median |depth error| per correction stage, one panel per surface class, one line per run.

usage: python tools/plot_stages.py runs/G/metrics/stages.json imgs/T243/G/stages.png "E=MoGe-2 (E)" "G=MoGe-1 (G)" "F=DA3 any-view (F)"
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOURS = ["#257de0", "#f47230", "#00b894"]                 # categorical slots 1-3 (validated all-pairs)
PANELS = [("all", "All surfaces"), ("floor", "Floor"), ("wall", "Wall"), ("ceiling", "Ceiling"), ("other", "Other"), ("4-8 m", "4–8 m away")]
STAGE_LABEL = {"scale": "scale fit", "scalemap": "+ scale map", "planes": "+ planes", "consensus": "+ consensus", "surface": "fused\nsurface"}


def main(src, out, labels):
    res = json.load(open(src)); runs = [lab.split("=", 1) for lab in labels]
    stages = list(STAGE_LABEL)
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True)
    for ax, (key, title) in zip(axs.ravel(), PANELS):
        top, ends = 0, []
        for (rid, name), col in zip(runs, COLOURS):
            y = [res[rid]["stages"][s][key]["median_cm"] for s in stages]; top = max(top, *y)
            ax.plot(range(len(stages)), y, color=col, lw=2, marker="o", ms=8, mec="white", mew=2, label=name, zorder=3)
            ends.append(y[-1])
        gap, placed = top * 0.08, []                                # end values, pushed apart so they don't overlap
        for v in sorted(ends):
            placed.append(max(v, placed[-1] + gap) if placed else v)
        for v, py in zip(sorted(ends), placed):
            ax.annotate(f"{v:.1f}", (len(stages) - 1, v), xytext=(len(stages) - 0.85, py), textcoords="data", va="center", fontsize=9, color="#191919")
        ax.set_title(title, loc="left", fontsize=11, color="#191919")
        ax.set_ylim(0, top * 1.12); ax.set_xlim(-0.3, len(stages) - 0.4)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bbbbbb")
        ax.tick_params(colors="#666666", labelsize=9)
    for ax in axs[:, 0]:
        ax.set_ylabel("median |error| (cm)", color="#666666", fontsize=9)
    for ax in axs[1]:
        ax.set_xticks(range(len(stages)), [STAGE_LABEL[s] for s in stages], fontsize=8.5)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=len(runs), frameon=False, fontsize=10)
    fig.suptitle("Depth error after each correction stage (22 panos, Matterport raycasts as reference)", x=0.01, ha="left", fontsize=12, color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out, dpi=130, facecolor="white")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
