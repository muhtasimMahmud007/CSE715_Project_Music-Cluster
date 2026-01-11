import os
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import GTZANLogMelDataset
from models import BetaVAE, beta_vae_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="results/phase3_beta_vae")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--latent_dim", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=4.0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = GTZANLogMelDataset(args.data_root)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    x0, _, _ = ds[0]
    input_shape = tuple(x0.shape)  # (C,H,W)

    model = BetaVAE(input_shape=input_shape, latent_dim=args.latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.out_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        seen = 0

        for x, _, _ in tqdm(dl, desc=f"Epoch {epoch}"):
            x = x.to(device)

            opt.zero_grad()
            x_hat, mu, logvar, z = model(x)
            loss, recon, kld = beta_vae_loss(x_hat, x, mu, logvar, beta=args.beta)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = x.size(0)
            total += loss.item() * bs
            seen += bs

        print(f"Epoch {epoch}: avg_loss={total/max(1,seen):.6f}")

        torch.save(
            {"state_dict": model.state_dict(), "input_shape": input_shape, "latent_dim": args.latent_dim, "beta": args.beta},
            os.path.join(args.out_dir, f"beta_vae_epoch{epoch}.pt")
        )

    torch.save(
        {"state_dict": model.state_dict(), "input_shape": input_shape, "latent_dim": args.latent_dim, "beta": args.beta},
        os.path.join(args.out_dir, "beta_vae_final.pt")
    )


if __name__ == "__main__":
    main()
