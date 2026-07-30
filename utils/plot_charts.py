from __future__ import annotations

from pathlib import Path

import os

os.environ["MPLCONFIGDIR"] = "/private/tmp/matplotlib_config"
Path("/private/tmp/matplotlib_config").mkdir(parents=True, exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _prepare_path(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def line_chart(
    path: str | Path,
    title: str,
    x_labels: list[str],
    series: dict[str, list[float]],
    width: int = 1200,
    height: int = 720,
) -> None:
    out = _prepare_path(path)
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    x = np.arange(len(next(iter(series.values())) if series else x_labels))
    for name, values in series.items():
        ax.plot(x[: len(values)], values, marker="o", linewidth=2.0, label=name)
    ax.set_title(title)
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def bar_chart(
    path: str | Path,
    title: str,
    categories: list[str],
    series: dict[str, list[float]],
    width: int = 1200,
    height: int = 720,
) -> None:
    out = _prepare_path(path)
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    x = np.arange(len(categories))
    names = list(series.keys())
    if not names:
        names = ["value"]
        series = {"value": [0.0 for _ in categories]}
    bar_w = 0.8 / max(len(names), 1)
    for idx, name in enumerate(names):
        values = series[name]
        offset = (idx - (len(names) - 1) / 2) * bar_w
        ax.bar(x + offset, values, width=bar_w, label=name)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
