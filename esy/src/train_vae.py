import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import os as _os
_os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # OpenMP workaround on Windows

from dataset import GTZANMFCCDataset
from vae import BasicVAE, vae_loss


def train_vae(
    data_root,
    out_dir,
    epochs=30,
    batch_size=64,
    latent_dim=32,
    lr=1e-4,
    beta_max=0.1,            # small but non-zero => actually a VAE
    beta_warmup_epochs=10,   # linear warmup to beta_max
    device=None
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = GTZANMFCCDataset(data_root)
    if len(dataset) == 0:
        raise RuntimeError(f"No audio files found in {data_root}")
    input_dim = dataset[0][0].shape[0]

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )

    model = BasicVAE(input_dim=input_dim, latent_dim=latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()

        if beta_warmup_epochs <= 0:
            beta = beta_max
        else:
            beta = beta_max * min(1.0, epoch / float(beta_warmup_epochs))

        total_loss = 0.0
        total_seen = 0

        for i, (x, _) in enumerate(tqdm(loader, desc=f"Epoch {epoch} (beta={beta:.4f})")):
            x = x.to(device)
            opt.zero_grad()
            x_hat, mu, logvar = model(x)

            loss = vae_loss(x_hat, x, mu, logvar, beta=beta)

            if torch.isnan(loss) or torch.isinf(loss):
                print("NaN/Inf loss detected. Skipping batch.")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            bs = x.shape[0]
            total_loss += loss.item() * bs
            total_seen += bs

            if epoch == 1 and i < 2:
                with torch.no_grad():
                    recon = torch.nn.functional.mse_loss(x_hat, x, reduction="mean")
                    kld_per_sample = -0.5 * torch.sum(
                        1 + logvar - mu.pow(2) - logvar.exp(), dim=1
                    )
                    kld = torch.mean(kld_per_sample)
                    print(f"[debug] batch {i}: recon={recon.item():.4f}, kld={kld.item():.4f}")

        avg_loss = total_loss / max(1, total_seen)
        print(f"Epoch {epoch}, avg_loss {avg_loss:.6f}")

        torch.save(model.state_dict(), os.path.join(out_dir, f"vae_epoch{epoch}.pt"))

    torch.save(model.state_dict(), os.path.join(out_dir, "vae_final.pt"))


if __name__ == "__main__":
    data_root = r"C:\715\data\genres"
    out_dir = "results/vae_basic"
    train_vae(data_root=data_root, out_dir=out_dir)
