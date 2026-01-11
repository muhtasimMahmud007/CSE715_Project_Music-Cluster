import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvVAE(nn.Module):
    """
    Expects x shape: (B, 1, n_mels, n_frames)
    """
    def __init__(self, input_shape=(1, 64, 128), latent_dim=32):
        super().__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim

        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(inplace=True),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            h = self.enc(dummy)
            self._enc_out_shape = h.shape[1:]  # (C,H,W)
            self._enc_out_dim = int(h.numel())

        self.fc_h = nn.Linear(self._enc_out_dim, 256)
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        self.fc_z = nn.Linear(latent_dim, 256)
        self.fc_unflatten = nn.Linear(256, self._enc_out_dim)

        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 4, 2, 1),
        )

    def encode(self, x):
        h = self.enc(x).view(x.size(0), -1)
        h = F.relu(self.fc_h(h))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.fc_z(z))
        h = self.fc_unflatten(h)
        h = h.view(z.size(0), *self._enc_out_shape)
        x_hat = self.dec(h)
        return x_hat

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)

        # Crop to match input if any 1-2 pixel mismatch happens
        _, _, H, W = x.shape
        x_hat = x_hat[:, :, :H, :W]
        return x_hat, mu, logvar


def vae_loss(recon_x, x, mu, logvar, beta=0.01):
    recon = F.mse_loss(recon_x, x, reduction="mean")
    kld_per_sample = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    kld = torch.mean(kld_per_sample)
    return recon + beta * kld
