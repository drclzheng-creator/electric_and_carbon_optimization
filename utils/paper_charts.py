from __future__ import annotations

import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/private/tmp/matplotlib_config"
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_objects.models import ZeroCarbonProblem


FONT_CANDIDATES = ["Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
PARK_COLORS = ["#5799C7", "#49AE91", "#E89A9D"]
LOAD_COLORS = ["#9B9B9B", "#F0D400", "#D9863B", "#48AA93", "#71D17A"]


def _style() -> None:
    plt.rcParams.update({
        "font.sans-serif": FONT_CANDIDATES,
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": "#777777",
        "legend.framealpha": 1.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save(fig: plt.Figure, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _hours(periods: int) -> np.ndarray:
    return np.arange(1, periods + 1)


def _pair_series(payload: dict, key: str) -> dict[tuple[int, int], np.ndarray]:
    source = payload[key] if key in payload else payload["nash"].get(key, {})
    parsed: dict[tuple[int, int], np.ndarray] = {}
    for pair, values in source.items():
        i, j = (int(item) for item in pair.split("-"))
        parsed[(i, j)] = np.asarray(values, dtype=float)
    return parsed


def _net_park_trade(payload: dict, key: str, parks: int, periods: int) -> np.ndarray:
    net = np.zeros((parks, periods))
    for (i, j), values in _pair_series(payload, key).items():
        net[i] += values
        net[j] -= values
    return net


def _stack_signed(ax: plt.Axes, x: np.ndarray, values: np.ndarray, labels: list[str]) -> None:
    positive = np.zeros(len(x))
    negative = np.zeros(len(x))
    for i, label in enumerate(labels):
        series = values[i]
        pos = np.maximum(series, 0)
        neg = np.minimum(series, 0)
        ax.bar(x, pos, width=0.78, bottom=positive, color=PARK_COLORS[i], label=label)
        ax.bar(x, neg, width=0.78, bottom=negative, color=PARK_COLORS[i])
        positive += pos
        negative += neg
    ax.axhline(0, color="#444444", linewidth=0.8)


def _ticks(ax: plt.Axes, periods: int) -> None:
    step = 2 if periods >= 12 else 1
    ax.set_xticks(np.arange(step, periods + 1, step))
    ax.set_xlim(0.5, periods + 0.5)


def _shift_profile(problem: ZeroCarbonProblem, payload: dict, park_index: int) -> np.ndarray:
    park = problem.parks[park_index]
    schedule = payload["schedules"][park.name]
    periods = problem.periods
    q = _net_park_trade(payload, "electricity_trade", len(problem.parks), periods)[park_index]
    cut_ratio = np.asarray(park.cut_ratio or [0.0] * periods)
    cut_saved = cut_ratio * np.asarray(park.base_load_kw) * np.asarray(schedule["cut"])
    shift = (
        np.asarray(schedule["buy"]) - np.asarray(schedule["sell"])
        + np.asarray(schedule["esd"]) - np.asarray(schedule["esc"])
        + np.asarray(schedule["evd"]) - np.asarray(schedule["evc"])
        + cut_saved - q
        - (np.asarray(park.base_load_kw) - np.asarray(park.renewable_kw))
    )
    return np.maximum(shift, 0)


def paper_load_profiles(path: str | Path, problem: ZeroCarbonProblem, payload: dict) -> None:
    """Paper-style Figure 2: park load composition and PV output."""
    _style()
    fig = plt.figure(figsize=(10.2, 7.4))
    grid = fig.add_gridspec(2, 4, hspace=0.50, wspace=0.72)
    fig.subplots_adjust(bottom=0.14, top=0.98)
    axes = [fig.add_subplot(grid[0, 1:3]), fig.add_subplot(grid[1, 0:2]), fig.add_subplot(grid[1, 2:4])]
    x = _hours(problem.periods)
    legend_labels = ["重要负荷", "可削减负荷", "可平移负荷", "EV智能充电", "光伏出力"]
    for i, (park, ax) in enumerate(zip(problem.parks, axes)):
        schedule = payload["schedules"][park.name]
        base = np.asarray(park.base_load_kw, dtype=float)
        cut_ratio = np.asarray(park.cut_ratio or [0.0] * problem.periods)
        cut_saved = cut_ratio * base * np.asarray(schedule["cut"])
        important = 0.72 * base
        curtailable = np.maximum(0.28 * base - cut_saved, 0)
        shift = _shift_profile(problem, payload, i)
        ev = np.maximum(np.asarray(schedule["evc"]) - np.asarray(schedule["evd"]), 0)
        bottom = np.zeros(problem.periods)
        for values, color, label in zip(
            (important, curtailable, shift, ev), LOAD_COLORS[:4], legend_labels[:4]
        ):
            ax.bar(x, values, width=0.78, bottom=bottom, color=color, label=label)
            bottom += values
        ax.plot(x, park.renewable_kw, color="#EEE86B", marker="o", markersize=2.4,
                linewidth=1.2, label=legend_labels[4])
        ax.set_ylabel("功率/kW")
        ax.set_xlabel("时间/h")
        _ticks(ax, problem.periods)
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        # Matplotlib fills a multi-row legend column-first. This source order
        # renders the desired visual rows: important/cut/shift, then EV/PV.
        order = ["重要负荷", "EV智能充电", "可削减负荷", "光伏出力", "可平移负荷"]
        ax.legend([by_label[label] for label in order], order,
                  loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.02),
                  borderpad=0.3, columnspacing=0.8, handletextpad=0.35)
        ax.text(0.5, -0.20, f"({chr(97+i)}) 园区{i+1}", transform=ax.transAxes,
                ha="center", va="top", fontsize=11)
    fig.text(0.5, 0.015, "图2  各园区典型日负荷组成与光伏出力", ha="center", fontsize=12)
    _save(fig, path)


def _price_panel(ax: plt.Axes, problem: ZeroCarbonProblem, payload: dict,
                 price_key: str, reference: np.ndarray, reference_label: str,
                 ylabel: str) -> None:
    x = _hours(problem.periods)
    ax.step(x, reference, where="mid", color="#777777", linestyle="--", linewidth=1.0,
            label=reference_label)
    colors = ["#E76F6A", "#5799C7", "#55A868"]
    for color, ((i, j), values) in zip(colors, _pair_series(payload, price_key).items()):
        ax.step(x, values, where="mid", linewidth=1.15, color=color, label=f"园区{i+1}-{j+1}")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("时间/h")
    _ticks(ax, problem.periods)
    ax.legend(loc="upper center", ncol=2, fontsize=8, borderpad=0.3,
              columnspacing=0.8, handletextpad=0.35)


def paper_electricity_trading(path: str | Path,
                              electricity_problem: ZeroCarbonProblem, electricity_payload: dict,
                              coupled_problem: ZeroCarbonProblem, coupled_payload: dict) -> None:
    """Paper-style Figure 3: electricity quantities and bilateral prices."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8), gridspec_kw={"hspace": 0.48, "wspace": 0.30})
    fig.subplots_adjust(bottom=0.15, top=0.98)
    cases = [(electricity_problem, electricity_payload, "场景2"),
             (coupled_problem, coupled_payload, "场景3")]
    for column, (problem, payload, label) in enumerate(cases):
        x = _hours(problem.periods)
        net = _net_park_trade(payload, "electricity_trade", len(problem.parks), problem.periods)
        _stack_signed(axes[0, column], x, net, [f"园区{i+1}" for i in range(len(problem.parks))])
        axes[0, column].set_ylabel("交换电功率/kW")
        axes[0, column].set_xlabel("时间/h")
        _ticks(axes[0, column], problem.periods)
        axes[0, column].legend(loc="upper center", ncol=3, fontsize=8, borderpad=0.3,
                               columnspacing=0.7, handletextpad=0.3)
        axes[0, column].text(0.5, -0.25, f"({chr(97+column)}) {label}的电能交易量",
                             transform=axes[0, column].transAxes, ha="center", va="top")
        _price_panel(axes[1, column], problem, payload, "electricity_prices",
                     np.asarray(problem.market.buy_price), "配网电价", "园区购电价格/(元/kWh)")
        axes[1, column].text(0.5, -0.18, f"({chr(99+column)}) {label}的电能交易价格",
                             transform=axes[1, column].transAxes, ha="center", va="top")
    fig.text(0.5, 0.015, "图3  不同场景下园区电能交易量及交易价格", ha="center", fontsize=12)
    _save(fig, path)


def paper_carbon_trading(path: str | Path, problem: ZeroCarbonProblem, payload: dict) -> None:
    """Paper-style Figure 4: carbon allowance quantities and prices."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"wspace": 0.30})
    fig.subplots_adjust(bottom=0.25, top=0.97)
    x = _hours(problem.periods)
    net = _net_park_trade(payload, "carbon_trade", len(problem.parks), problem.periods)
    _stack_signed(axes[0], x, net, [f"园区{i+1}" for i in range(len(problem.parks))])
    axes[0].set_ylabel("交易碳配额")
    axes[0].set_xlabel("时间/h")
    _ticks(axes[0], problem.periods)
    axes[0].legend(loc="upper center", ncol=3, fontsize=8, borderpad=0.3,
                   columnspacing=0.7, handletextpad=0.3)
    axes[0].text(0.5, -0.18, "(a) 场景3的碳配额交易量", transform=axes[0].transAxes,
                 ha="center", va="top")
    _price_panel(axes[1], problem, payload, "carbon_prices",
                 np.full(problem.periods, problem.market.carbon_price),
                 "基础碳价", "碳价/(元/t)")
    axes[1].text(0.5, -0.18, "(b) 场景3的碳配额交易价格", transform=axes[1].transAxes,
                 ha="center", va="top")
    fig.text(0.5, 0.02, "图4  电-碳协同场景下碳配额交易量及交易价格", ha="center", fontsize=12)
    _save(fig, path)
