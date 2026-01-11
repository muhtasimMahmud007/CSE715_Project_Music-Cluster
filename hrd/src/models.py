import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvEncoder(nn.Module):
    def __init__(self, input_shape=(1, 64, 128), out_dim=256):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)  # (B=1,C,H,W)
            h = self.enc(dummy)
            self._enc_out_shape = h.shape[1:]   # (C,H,W)
            self._enc_out_dim = int(h.numel())
        self.fc = nn.Linear(self._enc_out_dim, out_dim)

    def forward(self, x):
        h = self.enc(x).view(x.size(0), -1)
        return F.relu(self.fc(h))


class ConvDecoder(nn.Module):
    def __init__(self, input_shape=(1, 64, 128), in_dim=256):
        super().__init__()
        # input_shape is (C,H,W), NOT including batch dim
        self.input_shape = tuple(input_shape)

        # reuse same conv stack to infer encoder output shape/dim
        enc_tmp = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, *self.input_shape)
            h = enc_tmp(dummy)
            self._enc_out_shape = h.shape[1:]      # (C,H,W)
            self._enc_out_dim = int(h.numel())

        self.fc = nn.Linear(in_dim, self._enc_out_dim)

        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 4, 2, 1),
        )

    def forward(self, h):
        x = self.fc(h).view(h.size(0), *self._enc_out_shape)  # (B,128,h,w)
        x_hat = self.dec(x)                                   # (B,1,H',W')

        # FIX: crop using (C,H,W). ConvTranspose2d outputs are NCHW. [web:202]
        C, H, W = self.input_shape
        x_hat = x_hat[:, :, :H, :W]
        return x_hat


class BetaVAE(nn.Module):
    """
    Audio-only Beta-VAE.
    """
    def __init__(self, input_shape=(1, 64, 128), latent_dim=32):
        super().__init__()
        self.encoder = ConvEncoder(input_shape=input_shape, out_dim=256)
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        self.fc_z = nn.Linear(latent_dim, 256)
        self.decoder = ConvDecoder(input_shape=input_shape, in_dim=256)

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.fc_z(z))
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar, z


def kld_gaussian(mu, logvar):
    return torch.mean(-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))


def beta_vae_loss(x_hat, x, mu, logvar, beta=4.0):
    recon = F.mse_loss(x_hat, x, reduction="mean")
    kld = kld_gaussian(mu, logvar)
    return recon + beta * kld, recon, kld
