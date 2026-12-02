"""Self-checks. Run: python test_routes.py"""

from argparse import Namespace

import matplotlib

matplotlib.use("Agg")

import numpy as np

from evaluate_routes import NETWORKS, load_recorded, node_to_coordinate, plot_comparison, plot_routes, route_metrics
from wgan_route_generator import generate, permutations_for_cycle, train

# (accuracy %, MAE, RMSE, sMAPE %) per run 1-3, as published in the FYP report, Chapter 6.
REPORTED = {
    3: {"GAN": [(81.67, 0.1833, 0.1985, 77.32), (83.91, 0.1609, 0.1776, 75.76), (88.93, 0.1107, 0.1249, 71.77)],
        "WGAN": [(82.27, 0.1773, 0.2044, 77.52), (84.75, 0.1525, 0.1823, 74.50), (89.89, 0.1011, 0.1150, 71.86)]},
    4: {"GAN": [(80.87, 0.2869, 0.3317, 63.15), (81.38, 0.2794, 0.3296, 60.10), (84.23, 0.2365, 0.2907, 63.76)],
        "WGAN": [(80.91, 0.2864, 0.3208, 64.82), (83.22, 0.2518, 0.2835, 59.56), (87.40, 0.1890, 0.2073, 58.33)]},
}


def test_valid_routes():
    for nodes, count in ((3, 6), (4, 8)):
        routes = permutations_for_cycle(nodes)
        assert len(routes) == count
        assert all(sorted(r) == list(range(nodes)) for r in routes.tolist())


def test_recorded_runs_match_report():
    for nodes, models in load_recorded().items():
        valid = permutations_for_cycle(nodes)
        for model, runs in models.items():
            for run, expected in zip(runs, REPORTED[nodes][model], strict=True):
                _, *metrics = zip(*[route_metrics(r, valid) for r in run])
                got = [round(float(np.mean(m)), d) for m, d in zip(metrics, (2, 4, 4, 2))]
                assert got == list(expected), (nodes, model, got, expected)


def test_node_to_coordinate():
    for _, vertices in NETWORKS.values():
        for i, vertex in enumerate(vertices):
            assert node_to_coordinate(i, vertices) == vertex
            assert node_to_coordinate(i + len(vertices), vertices) == vertex
        assert node_to_coordinate(-1e-17, vertices) == vertices[0]


def test_plots_render():
    recorded = load_recorded()
    plot_routes(recorded[4]["WGAN"][0], 4, "smoke")
    plot_comparison(recorded)


def test_wgan_generates_valid_routes():
    args = Namespace(nodes=3, epochs=1, batch_size=8, latent_dim=4, hidden_dim=16, learning_rate=1e-4,
                     critic_steps=1, lambda_gp=10.0, reconstruction_weight=1.0, dataset_multiplier=2,
                     seed=0, log_every=1, checkpoint=None)
    generator, routes, device = train(args)
    valid = set(map(tuple, routes.tolist()))
    assert all(tuple(r) in valid for r in generate(generator, routes, 5, args.latent_dim, device))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
