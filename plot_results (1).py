"""
Plot Figure 1 of the paper from results.json.

Run:  python plot_results.py results.json figure1.png
"""
import json
import sys

import matplotlib.pyplot as plt

SHOW = {
    "Unimodal A (pixels)": ("Pixel view only", "#bbbbbb", 1.5),
    "Early fusion": ("Early fusion", "#888888", 1.5),
    "Late fusion (mean)": ("Late fusion", "#555555", 1.5),
    "Early fusion + modality-noise training": ("Fusion + noise training", "#1f6fd1", 2.5),
}


def main(path_in="results.json", path_out="figure1.png"):
    data = json.load(open(path_in))["results"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)

    ref = [r for r in data if r["method"] == "Unimodal B (structure)"]
    ax.axhline(ref[0]["acc_mean"], ls="--", color="#777777", lw=1.2,
               label=f"Structure view only (clean) {ref[0]['acc_mean']:.1f}%")

    for method, (label, color, lw) in SHOW.items():
        rows = [r for r in data if r["method"] == method]
        x = [r["noise_sd"] for r in rows]
        y = [r["acc_mean"] for r in rows]
        e = [r["acc_sd"] for r in rows]
        ax.errorbar(x, y, yerr=e, marker="o", ms=4, lw=lw, capsize=2, color=color,
                    label=f"{label} ({y[-1]:.1f}% at SD 8)")

    ax.set_xlabel("Noise standard deviation added to pixel view (pixel range 0-16)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Naive fusion collapses when one modality is corrupted;\n"
                 "noise-aware training holds", fontsize=10)
    fig.tight_layout()
    fig.savefig(path_out)
    print(f"Saved {path_out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
