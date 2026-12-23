"""Plot late-training cross-entropy directly from the eight node logs."""

import re

import numpy as np
import pandas as pd

from plot import ANALYSIS, GRID, OUT, RUNS, plt, save


LOG_ROOT = ANALYSIS.parents[1] / "output_emnlp"
RUN_DIRS = {
    "baseline": "spes_1b_slimpajama_50b_tokens_4nodes_mi100_ma0_md10000",
    "spes": "spes_1b_slimpajama_50b_tokens_4nodes_mi300_ma0.1_md10000",
}
STEP = re.compile(r"\[step=(\d+)/\d+,epoch=\d+\]")


def read_node(path):
    """Read the cross-entropy and cumulative token count for each training step."""
    records = np.full((25000, 2), np.nan)
    step = 0
    with path.open() as stream:
        for line in stream:
            if "[step=" in line and (match := STEP.search(line)):
                if int(match[1]) != step + 1:
                    raise ValueError(f"Unexpected step after {step} in {path}")
                step = int(match[1])
            elif step and line.startswith("    train/CrossEntropyLoss="):
                records[step - 1, 0] = float(line.split("=")[1])
            elif step and line.startswith("    throughput/total_tokens="):
                records[step - 1, 1] = int(line.split("=")[1].replace(",", ""))
    if not np.isfinite(records).all() or not np.all(np.diff(records[:, 1], prepend=0) == 524288):
        raise ValueError(f"Incomplete losses or unexpected token counts in {path}")
    return records


def main():
    result = {}
    window_size = 50
    for run, dirname in RUN_DIRS.items():
        nodes = np.stack([read_node(LOG_ROOT / dirname / f"node_{n:02d}" / "log.txt")
                          for n in range(4)])
        global_tokens = nodes[:, :, 1].sum(axis=0).astype(np.int64)
        loss = nodes[:, :, 0].mean(axis=0)
        start = 4 * len(loss) // 5
        ends = global_tokens[start + window_size - 1::window_size]
        means = loss[start:].reshape(-1, window_size).mean(axis=1)
        result[run] = pd.Series(means, index=ends, name=run)

    curves = pd.DataFrame(result)
    if curves.isna().any().any():
        raise ValueError("Token intervals differ between runs")
    curves.rename_axis("global_tokens_at_window_end").to_csv(OUT / "late_training_loss.csv")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9FA6AA", "axes.linewidth": .65,
                         "xtick.color": "#454C50", "ytick.color": "#454C50"})
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    fig.subplots_adjust(left=.17, right=.975, bottom=.23, top=.86)
    x = curves.index.to_numpy() / 1e9
    for run, label in [("baseline", "No merging"), ("spes", "With merging")]:
        style = RUNS[run]
        y = curves[run].to_numpy()
        ax.plot(x, y, color=style["color"], linestyle=style["linestyle"], label=label,
                lw=1.15, solid_joinstyle="round", dash_joinstyle="round")
    ax.set(xlabel="Training tokens (billions)", ylabel="Training loss (nats/token)",
           xlim=(41.94, 52.52), xticks=[42, 44, 46, 48, 50, 52],
           ylim=(2.73, 2.79), yticks=[2.73, 2.75, 2.77, 2.79])
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.015), ncols=2, frameon=False,
              handlelength=2.2, columnspacing=1.5, borderaxespad=0)
    ax.grid(axis="y", color=GRID, lw=.45)
    ax.tick_params(length=2.6, width=.65)
    ax.set_axisbelow(True)
    save(fig, "late_training_loss")


if __name__ == "__main__":
    main()
