"""Score real-valued generated routes against the valid ring routes and plot them."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from wgan_route_generator import permutations_for_cycle

NETWORKS = {
    3: ("Triangle", [(0, 0), (300, 300), (600, 0)]),
    4: ("Box", [(0, 0), (200, 0), (200, -200), (0, -200)]),
}
RECORDED_ROUTES = Path(__file__).with_name("recorded_routes.json")


def load_recorded() -> dict[int, dict[str, list]]:
    """Recorded generator outputs: {nodes: {model: [run, ...]}}, each run a list of routes."""
    return {int(nodes): models for nodes, models in json.loads(RECORDED_ROUTES.read_text()).items()}


def route_metrics(route, valid_routes: np.ndarray):
    """Snap a route to its nearest valid route; return (snapped, accuracy %, MAE, RMSE, sMAPE %)."""
    route = np.asarray(route, dtype=float)
    snapped = valid_routes[np.abs(valid_routes - route).mean(axis=1).argmin()]
    error = np.abs(route - snapped)
    accuracy = np.clip(100 * (1 - error.sum() / snapped.sum()), 0, 100)
    smape = 100 * np.mean(2 * error / (np.abs(snapped) + np.abs(route) + 1e-6))
    return snapped, accuracy, error.mean(), np.sqrt(np.mean(error**2)), smape


def run_accuracy(routes, valid_routes: np.ndarray) -> float:
    return float(np.mean([route_metrics(route, valid_routes)[1] for route in routes]))


def interpret_smape(smape: float) -> str:
    for limit, label in ((20, "Excellent"), (50, "Good"), (100, "Moderate")):
        if smape < limit:
            return label
    return "High Error"


def print_report(routes, valid_routes: np.ndarray) -> None:
    metrics = [route_metrics(route, valid_routes) for route in routes]
    print("Route Evaluation Report:")
    for i, (route, (snapped, accuracy, mae, rmse, smape)) in enumerate(zip(routes, metrics), 1):
        print(f"Route {i}:")
        print(f"  Generated: {np.round(route, 4).tolist()}")
        print(f"  Snapped:   {snapped.tolist()}")
        print(f"  Accuracy:  {accuracy:.2f}%")
        print(f"  MAE:       {mae:.4f}")
        print(f"  RMSE:      {rmse:.4f}")
        print(f"  sMAPE:     {smape:.2f}% ({interpret_smape(smape)})")

    _, accuracies, maes, rmses, smapes = zip(*metrics)
    print("\nSummary Statistics:")
    print(f"Average Accuracy: {np.mean(accuracies):.2f}%")
    print(f"Average MAE:      {np.mean(maes):.4f}")
    print(f"Average RMSE:     {np.mean(rmses):.4f}")
    print(f"Average sMAPE:    {np.mean(smapes):.2f}%")
    print(f"Best sMAPE:       {min(smapes):.2f}%")
    print(f"Worst sMAPE:      {max(smapes):.2f}%")


def node_to_coordinate(value: float, vertices) -> tuple[float, float]:
    """Map a scalar node value onto the ring perimeter; integer values land on the nodes."""
    n = len(vertices)
    value %= n
    i = min(int(value), n - 1)
    (x0, y0), (x1, y1) = vertices[i], vertices[(i + 1) % n]
    t = value - i
    return x0 + (x1 - x0) * t, y0 + (y1 - y0) * t


def plot_routes(routes, nodes: int, title: str) -> None:
    name, vertices = NETWORKS[nodes]
    ring_x, ring_y = zip(*vertices, vertices[0])
    plt.figure(figsize=(10, 10))
    plt.plot(ring_x, ring_y, "k-", linewidth=3, label=f"{name} Network")
    plt.scatter(ring_x[:-1], ring_y[:-1], c="red", s=150, edgecolors="black", zorder=5, label="Nodes")
    for i, (x, y) in enumerate(vertices):
        plt.annotate(f"J{i} ({x}, {y})", (x + 10, y + 10), fontsize=12, bbox=dict(facecolor="white", alpha=0.8))

    colors = plt.cm.tab20(np.linspace(0, 1, max(len(routes), 1)))
    for color, (i, route) in zip(colors, enumerate(routes, 1)):
        x, y = zip(*(node_to_coordinate(v, vertices) for v in [*route, route[0]]))
        plt.plot(x, y, "o-", color=color, lw=2.5, ms=8, markeredgecolor="black", label=f"Route {i}")
        for j in range(len(route)):
            plt.arrow(x[j], y[j], 0.8 * (x[j + 1] - x[j]), 0.8 * (y[j + 1] - y[j]), color=color,
                      head_width=10, head_length=12, lw=0, length_includes_head=True)

    plt.title(title, fontsize=14, pad=15)
    plt.xlabel("X position")
    plt.ylabel("Y position")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.axis("equal")
    plt.tight_layout()


def print_summary(recorded) -> None:
    """Mean metrics of every recorded run (the report's Chapter 6 numbers)."""
    print(f"{'Network':<9}{'Run':<8}{'Accuracy':>9}{'MAE':>8}{'RMSE':>8}{'sMAPE':>8}")
    for nodes, models in sorted(recorded.items()):
        valid = permutations_for_cycle(nodes)
        for model, runs in sorted(models.items()):
            for i, run in enumerate(runs, 1):
                _, acc, mae, rmse, smape = (np.mean(m, axis=0) for m in zip(*[route_metrics(r, valid) for r in run]))
                print(f"{NETWORKS[nodes][0]:<9}{f'{model} {i}':<8}{acc:>8.2f}%{mae:>8.4f}{rmse:>8.4f}{smape:>7.2f}%")


def plot_comparison(recorded) -> None:
    """Per-run accuracy, Triangle vs Box, one panel per model (report Figures 6.29 and 6.33)."""
    models = sorted(recorded[3])
    _, axes = plt.subplots(1, len(models), figsize=(12, 5), sharey=True)
    width = 0.35
    for ax, model in zip(axes, models):
        for k, nodes in enumerate(sorted(recorded)):
            valid = permutations_for_cycle(nodes)
            accuracies = [run_accuracy(run, valid) for run in recorded[nodes][model]]
            x = np.arange(1, len(accuracies) + 1)
            bars = ax.bar(x + (k - 0.5) * width, accuracies, width, label=NETWORKS[nodes][0])
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xticks(x, [f"{model} {i}" for i in x])
        ax.set_title(f"{model} accuracy: Triangle vs Box")
        ax.set_ylim(50, 100)
        ax.legend()
    axes[0].set_ylabel("Accuracy (%)")
    plt.tight_layout()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, choices=sorted(NETWORKS), default=4)
    parser.add_argument("--model", default="WGAN")
    parser.add_argument("--run", type=int, default=None, help="run number 1-3 to report (default: best)")
    parser.add_argument("--max-deviation", type=float, default=0.3,
                        help="plot only routes within this distance of every snapped node")
    parser.add_argument("--compare", action="store_true", help="print all run metrics and show the bar charts")
    args = parser.parse_args()

    recorded = load_recorded()
    if args.compare:
        print_summary(recorded)
        plot_comparison(recorded)
        plt.show()
        return

    valid = permutations_for_cycle(args.nodes)
    runs = recorded[args.nodes][args.model]
    accuracies = [run_accuracy(run, valid) for run in runs]
    for i, accuracy in enumerate(accuracies, 1):
        print(f"{args.model} run {i}: {accuracy:.2f}%")
    run = args.run if args.run is not None else int(np.argmax(accuracies)) + 1
    print(f"\n--- {args.model} run {run} ---")
    print_report(runs[run - 1], valid)

    close = [r for r in runs[run - 1] if np.abs(np.asarray(r) - route_metrics(r, valid)[0]).max() <= args.max_deviation]
    name = NETWORKS[args.nodes][0]
    plot_routes(close, args.nodes, f"{args.model} routes within ±{args.max_deviation} of real nodes ({name})")
    plt.show()


if __name__ == "__main__":
    main()
