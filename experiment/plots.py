import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#13756c", "#3467AC", "#D37736", "#554C86"]


def finish(fig, path):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper center", ncols=4)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def bars(path, title, labels, series, ylabel):
    fig, ax = plt.subplots(figsize=(11, 4.7))
    x = np.arange(len(labels))
    width = 0.75 / len(series)
    for i, (name, values) in enumerate(series.items()):
        rects = ax.bar(
            x + (i - (len(series) - 1) / 2) * width, values, width, color=COLORS[i], label=name
        )
        ax.bar_label(rects, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x, labels, rotation=18 if len(labels) > 5 else 0)
    ax.set(title=title, ylabel=ylabel, ylim=(0, 120), yticks=range(0, 101, 20))
    finish(fig, path)


def curves(path, logs):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, metric in zip(axes, "CF"):
        for i, (group, rows) in enumerate(logs.items()):
            ax.plot(
                [r["step"] for r in rows],
                [r[metric] for r in rows],
                ".-",
                color=COLORS[i],
                markersize=3,
                linewidth=0.9,
                label=group,
            )
        ax.set(
            ylabel="Raw correctness" if metric == "C" else "Format pass rate",
            ylim=(-3.1, 4.2) if metric == "C" else (-0.04, 1.22),
            yticks=range(-3, 4) if metric == "C" else np.linspace(0.0, 1.0, 6),
        )
    axes[-1].set_xlabel("Rollout step")
    finish(fig, path)
