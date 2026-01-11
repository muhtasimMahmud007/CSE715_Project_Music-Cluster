import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import GTZANLogMelDataset
from models import BetaVAE


def extract_latents(beta_ckpt, data_root, batch_size=64, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(beta_ckpt, map_location=device)
    input_shape = tuple(ck["input_shape"])
    latent_dim = int(ck["latent_dim"])

    model = BetaVAE(input_shape=input_shape, latent_dim=latent_dim).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    ds = GTZANLogMelDataset(data_root)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)

    Z, y = [], []
    with torch.no_grad():
        for x, yy, _ in dl:
            x = x.to(device)
            _, mu, logvar, z = model(x)
            Z.append(mu.cpu().numpy())  # deterministic
            y.append(yy.numpy())

    Z = np.concatenate(Z, axis=0)
    y = np.concatenate(y, axis=0)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    return Z, y
