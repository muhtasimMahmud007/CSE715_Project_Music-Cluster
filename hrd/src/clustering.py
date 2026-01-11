import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN

from dataset import GTZANLogMelDataset
from vae import ConvVAE


def extract_features(data_root, batch_size=64):
    ds = GTZANLogMelDataset(data_root)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    feats = []
    labels = []
    for x, y in loader:
        feats.append(x.view(x.size(0), -1).numpy())
        labels.append(y.numpy())

    X = np.concatenate(feats, axis=0)
    y = np.concatenate(labels, axis=0)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


def extract_latents(model_ckpt, data_root, latent_dim=32, batch_size=64, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = GTZANLogMelDataset(data_root)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    x0, _ = ds[0]
    input_shape = tuple(x0.shape)

    model = ConvVAE(input_shape=input_shape, latent_dim=latent_dim).to(device)
    model.load_state_dict(torch.load(model_ckpt, map_location=device))
    model.eval()

    Z = []
    y_all = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            mu, logvar = model.encode(x)
            Z.append(mu.cpu().numpy())      # deterministic embedding
            y_all.append(y.numpy())

    Z = np.concatenate(Z, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    return Z, y_all


def run_kmeans(X, n_clusters=10):
    return KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(X)


def run_agglomerative(X, n_clusters=10):
    return AgglomerativeClustering(n_clusters=n_clusters).fit_predict(X)


def run_dbscan(X, eps=0.7, min_samples=8):
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
