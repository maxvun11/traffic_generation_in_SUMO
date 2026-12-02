"""Unconstrained GAN / WGAN-GP baselines: generators emit real-valued routes that are snapped afterwards."""

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from evaluate_routes import print_report
from wgan_route_generator import get_device, gradient_penalty, permutations_for_cycle, seed_everything

LATENT_DIM = 5
DEFAULT_EPOCHS = {"gan": 9500, "wgan": 10000}


def mlp(in_dim: int, out_dim: int, hidden: int = 128, activation=nn.ReLU, batch_norm: bool = False) -> nn.Sequential:
    layers = []
    for dim in (in_dim, hidden):
        layers += [nn.Linear(dim, hidden), *([nn.BatchNorm1d(hidden)] if batch_norm else []), activation()]
    return nn.Sequential(*layers, nn.Linear(hidden, out_dim))


def train_wgan(loader: DataLoader, nodes: int, epochs: int, device: torch.device) -> nn.Module:
    generator, critic = mlp(LATENT_DIM, nodes).to(device), mlp(nodes, 1).to(device)
    g_opt = torch.optim.Adam(generator.parameters(), lr=4e-5, betas=(0.5, 0.9))
    c_opt = torch.optim.Adam(critic.parameters(), lr=4e-5, betas=(0.5, 0.9))

    for epoch in range(epochs):
        for (real,) in loader:
            real = real.to(device)
            for _ in range(5):
                fake = generator(torch.randn(len(real), LATENT_DIM, device=device)).detach()
                c_opt.zero_grad()
                c_loss = critic(fake).mean() - critic(real).mean() + gradient_penalty(critic, real, fake, 10.0)
                c_loss.backward()
                c_opt.step()

            g_opt.zero_grad()
            g_loss = -critic(generator(torch.randn(len(real), LATENT_DIM, device=device))).mean()
            g_loss.backward()
            g_opt.step()
        if epoch % 500 == 0:
            print(f"Epoch {epoch}/{epochs} C-Loss: {c_loss.item():.4f} G-Loss: {g_loss.item():.4f}")
    return generator


def train_gan(loader: DataLoader, nodes: int, epochs: int, device: torch.device) -> nn.Module:
    generator = mlp(LATENT_DIM, nodes, batch_norm=True).to(device)
    discriminator = mlp(nodes, 1, activation=lambda: nn.LeakyReLU(0.2)).to(device)
    for module in (*generator.modules(), *discriminator.modules()):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0.0, 0.02)
            nn.init.zeros_(module.bias)
    criterion = nn.BCEWithLogitsLoss()
    g_opt = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.0, 0.9))
    d_opt = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.0, 0.9))

    for epoch in range(epochs):
        sigma = 0.05 * (1 - epoch / epochs)  # instance noise annealed to zero
        for (real,) in loader:
            real = real.to(device)
            batch = len(real)
            for _ in range(2):
                fake = generator(torch.randn(batch, LATENT_DIM, device=device)).detach()
                # one-sided label smoothing with 5% of labels flipped
                real_lbl = torch.empty(batch, device=device).uniform_(0.85, 0.95)
                fake_lbl = torch.zeros(batch, device=device)
                flip = torch.rand(batch, device=device) < 0.05
                real_lbl[flip], fake_lbl[flip] = 0.0, real_lbl[flip]

                d_opt.zero_grad()
                d_loss = (
                    criterion(discriminator(real + sigma * torch.randn_like(real)).squeeze(1), real_lbl)
                    + criterion(discriminator(fake + sigma * torch.randn_like(fake)).squeeze(1), fake_lbl)
                ) / 2
                d_loss.backward()
                d_opt.step()

            g_opt.zero_grad()
            fake = generator(torch.randn(batch, LATENT_DIM, device=device))
            g_loss = criterion(discriminator(fake).squeeze(1), torch.ones(batch, device=device))
            g_loss.backward()
            g_opt.step()
        if epoch % 500 == 0:
            print(f"Epoch {epoch}/{epochs} D-Loss: {d_loss.item():.4f} G-Loss: {g_loss.item():.4f}")
    return generator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(DEFAULT_EPOCHS), default="wgan")
    parser.add_argument("--nodes", type=int, choices=(3, 4), default=4)
    parser.add_argument("--epochs", type=int, default=None, help="default: 9500 for gan, 10000 for wgan")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    valid = permutations_for_cycle(args.nodes)
    loader = DataLoader(TensorDataset(torch.tensor(valid, dtype=torch.float32)), batch_size=4, shuffle=True, drop_last=True)
    train = train_gan if args.model == "gan" else train_wgan
    generator = train(loader, args.nodes, args.epochs or DEFAULT_EPOCHS[args.model], device)

    # Sampled in train mode like the original experiments, so the GAN's BatchNorm uses batch statistics.
    with torch.no_grad():
        routes = generator(torch.randn(args.num_samples, LATENT_DIM, device=device)).cpu().numpy()
    print_report(routes.tolist(), valid)


if __name__ == "__main__":
    main()
