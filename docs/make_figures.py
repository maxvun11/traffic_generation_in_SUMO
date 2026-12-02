"""Regenerate the README charts (light + dark variants) into docs/img. Run: python docs/make_figures.py"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_routes import NETWORKS, load_recorded, node_to_coordinate, route_metrics  # noqa: E402
from wgan_route_generator import permutations_for_cycle  # noqa: E402

OUT = ROOT / "docs" / "img"
LOGS = json.loads((ROOT / "docs" / "training_logs.json").read_text())
RECORDED = load_recorded()

# Categorical slots 1-3 validated all-pairs for CVD in both modes (dataviz reference palette).
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  series=["#257de0", "#f47230", "#00b894"]),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 series=["#338ced", "#e76624", "#00a888"]),
}


def style(t: dict) -> None:
    plt.rcParams.update({
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "text.color": t["ink"], "axes.labelcolor": t["ink2"], "axes.titlecolor": t["ink"],
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.edgecolor": t["axis"],
        "xtick.color": t["ink2"], "ytick.color": t["ink2"], "axes.grid": True, "grid.color": t["grid"],
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.labelcolor": t["ink"], "lines.linewidth": 2,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })


def draw_network(ax, nodes: int, t: dict) -> None:
    vertices = NETWORKS[nodes][1]
    ring = np.array([*vertices, vertices[0]])
    ax.plot(ring[:, 0], ring[:, 1], color=t["axis"], lw=7, zorder=1, solid_capstyle="round")
    for i, (x, y) in enumerate(vertices):
        ax.annotate(f"J{i}", (x, y), xytext=(0, 9 if y >= np.mean(ring[:, 1]) else -16),
                    textcoords="offset points", ha="center", color=t["ink2"], fontsize=9)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.axis("off")


def fig_snapping(t: dict):
    route = RECORDED[4]["WGAN"][2][0]  # [2.0192, 2.9557, -0.0317, 1.139] from Box WGAN run 3
    snapped, accuracy, *_ = route_metrics(route, permutations_for_cycle(4))
    vertices = NETWORKS[4][1]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    draw_network(ax, 4, t)
    gen = np.array([node_to_coordinate(v, vertices) for v in [*route, route[0]]])
    ax.plot(gen[:, 0], gen[:, 1], color=t["series"][0], marker="o", ms=8, mec=t["surface"], mew=2,
            zorder=3, label=f"Generated  {np.round(route, 2).tolist()}")
    snap = np.array([vertices[int(s)] for s in snapped])
    ax.scatter(snap[:, 0], snap[:, 1], s=180, facecolor="none", edgecolor=t["series"][1], lw=2.5, zorder=2,
               label=f"Snapped    {snapped.tolist()}")
    for k, ((gx, gy), v) in enumerate(zip(gen[:-1], route), 1):
        ax.annotate(f"{k}: {v:.2f}", (gx, gy), xytext=(12, 4), textcoords="offset points",
                    color=t["ink"], fontsize=9)
    ax.set_title(f"Snapping one generated route: accuracy {accuracy:.1f}%", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, prop={"family": "monospace", "size": 9})
    ax.margins(0.12)
    return fig


def fig_best_routes(t: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, nodes in zip(axes, (3, 4)):
        valid = permutations_for_cycle(nodes)
        run = RECORDED[nodes]["WGAN"][2]
        draw_network(ax, nodes, t)
        vertices = NETWORKS[nodes][1]
        for route in run:
            pts = np.array([node_to_coordinate(v, vertices) for v in [*route, route[0]]])
            ax.plot(pts[:, 0], pts[:, 1], color=t["series"][0], alpha=0.55, zorder=2)
            ax.scatter(pts[:-1, 0], pts[:-1, 1], s=40, color=t["series"][0], edgecolor=t["surface"], lw=1.5, zorder=3)
        accuracy = np.mean([route_metrics(r, valid)[1] for r in run])
        ax.set_title(f"{NETWORKS[nodes][0]} WGAN, run 3 ({accuracy:.2f}%)", loc="left")
        ax.margins(0.1)
        ax.set_anchor("N")
    fig.suptitle("All 8 generated routes of the best run, drawn over the real network (gray)",
                 x=0.02, ha="left", color=t["ink2"], fontsize=10)
    fig.tight_layout()
    return fig


def fig_metrics(t: dict):
    metrics = [("Accuracy (%)", 1, "higher is better"), ("MAE", 2, "lower is better"),
               ("RMSE", 3, "lower is better"), ("sMAPE (%)", 4, "lower is better")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    for ax, (label, idx, hint) in zip(axes, metrics):
        for row, nodes in enumerate((3, 4)):
            valid = permutations_for_cycle(nodes)
            for k, model in enumerate(("GAN", "WGAN")):
                values = [np.mean([route_metrics(r, valid)[idx] for r in run]) for run in RECORDED[nodes][model]]
                y = row + (k - 0.5) * 0.32
                color = t["series"][k]
                ax.scatter(values, [y] * 3, s=36, color=color, alpha=0.45, edgecolor="none", zorder=2)
                ax.scatter(np.mean(values), y, s=110, color=color, edgecolor=t["surface"], lw=2, zorder=3,
                           label=model if row == 0 and ax is axes[0] else None)
        ax.set_title(label, loc="left")
        ax.set_xlabel(hint, fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.15)
    axes[0].set_yticks([0, 1], ["Triangle", "Box"])
    axes[0].set_ylim(1.6, -0.6)
    fig.legend(loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=2)
    fig.text(0.99, 0.965, "Small dots: individual runs. Large dots: mean of 3 runs.", ha="right",
             color=t["ink2"], fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def fig_smape_zero(t: dict):
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    labels = ("Snapped node = 0", "Snapped node ≠ 0")
    for row, nodes in enumerate((3, 4)):
        valid = permutations_for_cycle(nodes)
        terms = {True: [], False: []}
        for runs in RECORDED[nodes].values():
            for run in runs:
                for route in run:
                    g = np.asarray(route)
                    s = route_metrics(route, valid)[0]
                    for gi, si in zip(g, s):
                        terms[si == 0].append(200 * abs(gi - si) / (abs(gi) + abs(si) + 1e-6))
        for k, is_zero in enumerate((True, False)):
            value = np.mean(terms[is_zero])
            y = row + (k - 0.5) * 0.38
            ax.barh(y, value, height=0.3, color=t["series"][k], label=labels[k] if row == 0 else None)
            ax.annotate(f"{value:.0f}%", (value, y), xytext=(5, 0), textcoords="offset points",
                        va="center", color=t["ink"], fontsize=9)
    ax.set_yticks([0, 1], ["Triangle\n(1 of 3 positions is 0)", "Box\n(1 of 4 positions is 0)"])
    ax.set_ylim(1.6, -0.6)
    ax.set_xlim(0, 220)
    ax.set_xlabel("Mean sMAPE contribution per route position (%), all 12 runs")
    ax.grid(axis="y", visible=False)
    ax.set_title("Why sMAPE favours the box: positions snapped to node 0 score close to 200%", loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.tight_layout()
    return fig


def fig_losses(t: dict):
    names = ["Triangle GAN", "Triangle WGAN", "Box GAN", "Box WGAN"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex="col")
    for col, name in enumerate(names):
        log = LOGS[name]
        judge = "Critic" if "WGAN" in name else "Discriminator"
        for row, (key, label) in enumerate((("generator_loss", "Generator loss"), ("judge_loss", f"{judge} loss"))):
            ax = axes[row, col]
            for k, values in enumerate(log[key]):
                ax.plot(log["epochs"], values, color=t["series"][k], marker="o", ms=4,
                        label=f"Run {k + 1}" if row == col == 0 else None)
            ax.set_title(f"{name}: {label}" if row == 0 else label, loc="left", fontsize=10)
            if row == 1:
                ax.set_xlabel("Epoch")
    fig.legend(loc="upper right", ncol=3, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Training losses (appendix logs of the report)", x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


FIGURES = {"snapping": fig_snapping, "best-routes": fig_best_routes, "metrics": fig_metrics,
           "smape-zero": fig_smape_zero, "losses": fig_losses}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, theme in THEMES.items():
        style(theme)
        for name, make in FIGURES.items():
            fig = make(theme)
            fig.savefig(OUT / f"{name}-{mode}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote docs/img/{name}-{mode}.png")
