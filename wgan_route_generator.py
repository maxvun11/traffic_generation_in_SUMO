"""Constrained WGAN-GP for generating valid node permutations."""

import argparse
import itertools
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def permutations_for_cycle(num_nodes: int, include_reversals: bool = True) -> np.ndarray:
    """Create cyclic routes in either direction for a complete cycle."""
    routes = set()
    for start in range(num_nodes):
        for route in itertools.permutations(range(num_nodes)):
            if route[0] != start:
                continue
            expected = (tuple((start + offset) % num_nodes for offset in range(num_nodes)),
                        tuple((start - offset) % num_nodes for offset in range(num_nodes)))
            if include_reversals:
                routes.update(expected)
            else:
                routes.add(expected[0])
    return np.asarray(sorted(routes), dtype=np.float32)


def one_hot_routes(routes: np.ndarray, num_nodes: int) -> torch.Tensor:
    result = np.zeros((len(routes), num_nodes, num_nodes), dtype=np.float32)
    for route_index, route in enumerate(routes):
        for position, node in enumerate(route.astype(np.int64)):
            result[route_index, position, node] = 1.0
    return torch.from_numpy(result)


def sinkhorn(logits: torch.Tensor, iterations: int = 20, temperature: float = 1.0) -> torch.Tensor:
    """Convert logits into a differentiable, approximately doubly stochastic matrix."""
    matrix = logits / temperature
    for _ in range(iterations):
        matrix = matrix - torch.logsumexp(matrix, dim=-1, keepdim=True)
        matrix = matrix - torch.logsumexp(matrix, dim=-2, keepdim=True)
    return matrix.exp()


def hard_assignment(soft_matrix: torch.Tensor, valid_routes: np.ndarray) -> torch.Tensor:
    """Select the valid route with the highest score for each generated sample."""
    num_nodes = soft_matrix.shape[-1]
    output = torch.zeros_like(soft_matrix)
    for batch_index in range(soft_matrix.shape[0]):
        best_route = None
        best_score = -float("inf")
        matrix = soft_matrix[batch_index].detach().cpu().numpy()
        for route in valid_routes.astype(np.int64):
            score = sum(matrix[position, node] for position, node in enumerate(route))
            if score > best_score:
                best_score = score
                best_route = tuple(route)
        for position, node in enumerate(best_route):
            output[batch_index, position, node] = 1.0
    return output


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
            nn.Linear(num_nodes * num_nodes, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, route: torch.Tensor) -> torch.Tensor:
        batch_size = route.shape[0]
        return self.net(route.reshape(batch_size, -1))


def gradient_penalty(
    critic: nn.Module,
    real_routes: torch.Tensor,
    fake_routes: torch.Tensor,
    device: torch.device,
    lambda_gp: float,
) -> torch.Tensor:
    batch_size = real_routes.shape[0]
    alpha = torch.rand(batch_size, 1, 1, device=device)
    interpolated = alpha * real_routes + (1.0 - alpha) * fake_routes
    interpolated.requires_grad_(True)

    scores = critic(interpolated)
    gradients = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.reshape(batch_size, -1)
    return lambda_gp * ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()


def train(args: argparse.Namespace) -> tuple[Generator, np.ndarray, torch.device]:
    seed_everything(args.seed)
    device = get_device()
    routes = permutations_for_cycle(args.num_nodes)

    real_routes_np = one_hot_routes(routes, args.num_nodes)
    real_routes = real_routes_np.repeat(args.dataset_multiplier, 1, 1)
    dataset = TensorDataset(real_routes)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )

    generator = Generator(args.latent_dim, args.hidden_dim, args.num_nodes).to(device)
    critic = Critic(args.num_nodes, args.hidden_dim).to(device)
    g_optimizer = optim.Adam(
        generator.parameters(), lr=args.learning_rate, betas=(0.5, 0.9)
    )
    c_optimizer = optim.Adam(
        critic.parameters(), lr=args.learning_rate, betas=(0.5, 0.9)
    )

    for epoch in range(1, args.epochs + 1):
        for (real_batch,) in dataloader:
            real_batch = real_batch.to(device)
            batch_size = real_batch.shape[0]

            critic_loss_value = None
            for _ in range(args.critic_steps):
                noise = torch.randn(batch_size, args.latent_dim, device=device)
                fake_batch = generator(noise)

                c_optimizer.zero_grad()
                critic_loss = critic(fake_batch).mean() - critic(real_batch).mean()
                critic_loss = critic_loss + gradient_penalty(
                    critic,
                    real_batch,
                    fake_batch,
                    device,
                    args.lambda_gp,
                )
                critic_loss.backward()
                c_optimizer.step()
                critic_loss_value = critic_loss.item()

            g_optimizer.zero_grad()
            noise = torch.randn(batch_size, args.latent_dim, device=device)
            fake_batch = generator(noise)
            wasserstein_loss = -critic(fake_batch).mean()

            target_index = torch.randint(
                0, real_batch.shape[0], (batch_size,), device=device
            )
            target_batch = real_batch[target_index]
            reconstruction_loss = nn.functional.mse_loss(fake_batch, target_batch)
            generator_loss = wasserstein_loss + args.reconstruction_weight * reconstruction_loss
            generator_loss.backward()
            g_optimizer.step()

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch}/{args.epochs} "
                f"C-Loss: {critic_loss_value:.4f} "
                f"G-Loss: {generator_loss.item():.4f}"
            )

    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "generator_state_dict": generator.state_dict(),
                "critic_state_dict": critic.state_dict(),
                "routes": routes,
                "args": vars(args),
            },
            checkpoint_path,
        )
        print(f"Saved checkpoint: {checkpoint_path}")

    return generator, routes, device


def generate(
    generator: Generator,
    routes: np.ndarray,
    num_nodes: int,
    num_samples: int,
    latent_dim: int,
    device: torch.device,
) -> list[list[int]]:
    generator.eval()
    with torch.no_grad():
        noise = torch.randn(num_samples, latent_dim, device=device)
        soft_routes = generator(noise)
        hard_routes = hard_assignment(soft_routes.cpu(), routes).cpu()

    generated = []
    for hard_route in hard_routes:
        generated.append(torch.argmax(hard_route, dim=-1).tolist())
    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WGAN-GP to generate valid routes.")
    parser.add_argument("--nodes", dest="num_nodes", type=int, choices=(3, 4), default=4)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--latent-dim", dest="latent_dim", type=int, default=16)
    parser.add_argument("--hidden-dim", dest="hidden_dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--critic-steps", type=int, default=3)
    parser.add_argument("--lambda-gp", dest="lambda_gp", type=float, default=10.0)
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--dataset-multiplier", type=int, default=100)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 2:
        raise ValueError("--batch-size must be at least 2")

    generator, routes, device = train(args)
    generated = generate(
        generator,
        routes,
        args.num_nodes,
        args.num_samples,
        args.latent_dim,
        device,
    )

    unique_count = len(set(map(tuple, generated)))
    print("Generated routes:")
    for index, route in enumerate(generated, 1):
        print(f"  Route {index}: {route}")
    print(
        f"Valid routes: {len(generated)}/{len(generated)} "
        f"| Unique routes: {unique_count}/{len(generated)}"
    )


if __name__ == "__main__":
    main()
