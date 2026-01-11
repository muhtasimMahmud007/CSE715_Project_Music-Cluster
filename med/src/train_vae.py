import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import os as _os
_os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dataset import GTZANLogMelDataset
from vae import ConvVAE, vae_loss


def train_vae(
    data_root,
    out_dir,
    epochs=30,
    batch_size=32,
    latent_dim=32,
    lr=1e-3,
    beta_max=0.01,
    beta_warmup_epochs=30,
    device=None
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = GTZANLogMelDataset(data_root)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

    x0, _ = ds[0]
    input_shape = tuple(x0.shape)

    model = ConvVAE(input_shape=input_shape, latent_dim=latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        beta = beta_max if beta_warmup_epochs <= 0 else beta_max * min(1.0, epoch / float(beta_warmup_epochs))

        total_loss = 0.0
        total_seen = 0

        for x, _ in tqdm(loader, desc=f"Epoch {epoch} (beta={beta:.4f})"):
            x = x.to(device)
            opt.zero_grad()

            x_hat, mu, logvar = model(x)
            loss = vae_loss(x_hat, x, mu, logvar, beta=beta)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = x.size(0)
            total_loss += loss.item() * bs
            total_seen += bs

        avg_loss = total_loss / max(1, total_seen)
        print(f"Epoch {epoch}: avg_loss={avg_loss:.6f}")

        torch.save(model.state_dict(), os.path.join(out_dir, f"vae_epoch{epoch}.pt"))

    torch.save(model.state_dict(), os.path.join(out_dir, "vae_final.pt"))


if __name__ == "__main__":
    data_root = r"C:\715\data\genres"
    out_dir = "results/vae_conv_logmel"
    train_vae(data_root=data_root, out_dir=out_dir)
