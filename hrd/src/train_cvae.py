import os
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import HybridDataset
from models import MultimodalCVAE, cvae_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="results/phase3_cvae")
    p.add_argument("--lyrics_npz", type=str, default="")
    p.add_argument("--lyrics_dim", type=int, default=384)
    p.add_argument("--n_classes", type=int, default=10)

    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--latent_dim", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)

    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--lyrics_weight", type=float, default=1.0)
    p.add_argument("--use_lyrics_recon", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = HybridDataset(audio_root=args.data_root, lyrics_npz=args.lyrics_npz, lyrics_dim=args.lyrics_dim)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    x0_audio, x0_lyrics, y0, _ = ds[0]
    input_shape = tuple(x0_audio.shape)

    model = MultimodalCVAE(
        input_shape=input_shape,
        latent_dim=args.latent_dim,
        n_classes=args.n_classes,
        lyrics_dim=args.lyrics_dim,
        use_lyrics_recon=args.use_lyrics_recon
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.out_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        seen = 0

        for x_audio, x_lyrics, y, _ in tqdm(dl, desc=f"Epoch {epoch}"):
            x_audio = x_audio.to(device)
            x_lyrics = x_lyrics.to(device)
            y = y.to(device)

            opt.zero_grad()
            x_audio_hat, x_lyrics_hat, mu, logvar, _ = model(x_audio, x_lyrics, y)

            loss, ra, rl, kld = cvae_loss(
                x_audio_hat, x_audio, x_lyrics_hat, x_lyrics, mu, logvar,
                beta=args.beta, lyrics_weight=args.lyrics_weight
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = x_audio.size(0)
            total += loss.item() * bs
            seen += bs

        print(f"Epoch {epoch}: avg_loss={total/max(1,seen):.6f}")

        torch.save(
            {
                "state_dict": model.state_dict(),
                "input_shape": input_shape,
                "latent_dim": args.latent_dim,
                "n_classes": args.n_classes,
                "lyrics_dim": args.lyrics_dim,
                "use_lyrics_recon": args.use_lyrics_recon
            },
            os.path.join(args.out_dir, f"cvae_epoch{epoch}.pt")
        )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_shape": input_shape,
            "latent_dim": args.latent_dim,
            "n_classes": args.n_classes,
            "lyrics_dim": args.lyrics_dim,
            "use_lyrics_recon": args.use_lyrics_recon
        },
        os.path.join(args.out_dir, "cvae_final.pt")
    )


if __name__ == "__main__":
    main()
