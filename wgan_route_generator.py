"""Constrained WGAN-GP that generates valid cyclic routes as node permutations."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def permutations_for_cycle(num_nodes: int) -> np.ndarray:
    """Every route around a ring network: each start node, both directions."""
    routes = {
        tuple((start + step * offset) % num_nodes for offset in range(num_nodes))
        for start in range(num_nodes)
        for step in (1, -1)
    }
    return np.array(sorted(routes), dtype=np.int64)


def one_hot_routes(routes: np.ndarray) -> torch.Tensor:
    """(routes, positions) node indices -> (routes, positions, nodes) one-hot matrices."""
    return F.one_hot(torch.from_numpy(routes), routes.shape[1]).float()


def sinkhorn(logits: torch.Tensor, iterations: int = 20) -> torch.Tensor:
    """Convert logits into a differentiable, approximately doubly stochastic matrix."""
    for _ in range(iterations):
        logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        logits = logits - torch.logsumexp(logits, dim=-2, keepdim=True)
    return logits.exp()


class Generator(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, num_nodes: int):
        super().__init__()
        self.num_nodes = num_nodes
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, num_nodes * num_nodes),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        logits = self.net(noise).reshape(-1, self.num_nodes, self.num_nodes)
        gumbel = -torch.empty_like(logits).exponential_().log()
        return sinkhorn(logits + 0.1 * gumbel)


class Critic(nn.Module):
    def __init__(self, num_nodes: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_nodes * num_nodes, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, route: torch.Tensor) -> torch.Tensor:
        return self.net(route)


def gradient_penalty(
    critic: nn.Module, real: torch.Tensor, fake: torch.Tensor, lambda_gp: float
) -> torch.Tensor:
    alpha = torch.rand(real.shape[0], *[1] * (real.dim() - 1), device=real.device)
    interpolated = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    scores = critic(interpolated)
    gradients = torch.autograd.grad(
        scores, interpolated, torch.ones_like(scores), create_graph=True
    )[0]
    return lambda_gp * ((gradients.flatten(1).norm(2, dim=1) - 1.0) ** 2).mean()


def train(args: argparse.Namespace) -> tuple[Generator, np.ndarray, torch.device]:
    seed_everything(args.seed)
    device = get_device()
    routes = permutations_for_cycle(args.nodes)
    real_routes = one_hot_routes(routes).repeat(args.dataset_multiplier, 1, 1)
    dataloader = DataLoader(TensorDataset(real_routes), batch_size=args.batch_size, shuffle=True)

    generator = Generator(args.latent_dim, args.hidden_dim, args.nodes).to(device)
    critic = Critic(args.nodes, args.hidden_dim).to(device)
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=args.learning_rate, betas=(0.5, 0.9))
    c_optimizer = torch.optim.Adam(critic.parameters(), lr=args.learning_rate, betas=(0.5, 0.9))

    for epoch in range(1, args.epochs + 1):
        for (real_batch,) in dataloader:
            real_batch = real_batch.to(device)
            batch_size = real_batch.shape[0]

            for _ in range(args.critic_steps):
                fake_batch = generator(torch.randn(batch_size, args.latent_dim, device=device)).detach()
                c_optimizer.zero_grad()
                critic_loss = (
                    critic(fake_batch).mean()
                    - critic(real_batch).mean()
                    + gradient_penalty(critic, real_batch, fake_batch, args.lambda_gp)
                )
                critic_loss.backward()
                c_optimizer.step()

            g_optimizer.zero_grad()
            fake_batch = generator(torch.randn(batch_size, args.latent_dim, device=device))
            target_batch = real_batch[torch.randint(0, batch_size, (batch_size,), device=device)]
            generator_loss = -critic(fake_batch).mean() + args.reconstruction_weight * F.mse_loss(
                fake_batch, target_batch
            )
            generator_loss.backward()
            g_optimizer.step()

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch}/{args.epochs} "
                f"C-Loss: {critic_loss.item():.4f} "
                f"G-Loss: {generator_loss.item():.4f}"
            )

    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "generator_state_dict": generator.state_dict(),
                "critic_state_dict": critic.state_dict(),
                "routes": routes,
                "args": vars(args),
            },
            args.checkpoint,
        )
        print(f"Saved checkpoint: {args.checkpoint}")

    return generator, routes, device


def generate(
    generator: Generator, routes: np.ndarray, num_samples: int, latent_dim: int, device: torch.device
) -> list[list[int]]:
    """Sample soft permutations and snap each to the valid route it scores highest on."""
    generator.eval()
    with torch.no_grad():
        soft_routes = generator(torch.randn(num_samples, latent_dim, device=device)).cpu()
    scores = torch.einsum("bij,rij->br", soft_routes, one_hot_routes(routes))
    return routes[scores.argmax(dim=1).numpy()].tolist()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WGAN-GP to generate valid routes.")
    parser.add_argument("--nodes", type=int, choices=(3, 4), default=4)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--critic-steps", type=int, default=3)
    parser.add_argument("--lambda-gp", type=float, default=10.0)
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--dataset-multiplier", type=int, default=100)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generator, routes, device = train(args)
    generated = generate(generator, routes, args.num_samples, args.latent_dim, device)

    print("Generated routes:")
    for index, route in enumerate(generated, 1):
        print(f"  Route {index}: {route}")
    unique_count = len(set(map(tuple, generated)))
    print(f"Unique routes: {unique_count}/{len(generated)} (all valid by construction)")


if __name__ == "__main__":
    main()
