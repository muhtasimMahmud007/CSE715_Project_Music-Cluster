import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN

from dataset import GTZANMFCCDataset
from vae import BasicVAE


def extract_features(
    data_root,
    batch_size=64,
):
    dataset = GTZANMFCCDataset(data_root)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    feats = []
    labels = []
    for x, y in loader:
        feats.append(x.numpy())
        labels.append(y.numpy())

    X = np.concatenate(feats, axis=0)
    y = np.concatenate(labels, axis=0)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


def extract_latents(
    model_ckpt,
    data_root,
    latent_dim=32,
    batch_size=64,
    device=None
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = GTZANMFCCDataset(data_root)
    input_dim = dataset[0][0].shape[0]
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model = BasicVAE(input_dim=input_dim, latent_dim=latent_dim).to(device)

    ckpt_obj = torch.load(model_ckpt, map_location=device)
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
        model.load_state_dict(ckpt_obj["state_dict"])
    else:
        model.load_state_dict(ckpt_obj)

    model.eval()

    latents = []
    labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            mu, logvar = model.encode(x)
            z = mu  # deterministic embedding
            latents.append(z.cpu().numpy())
            labels.append(y.numpy())

    latents = np.concatenate(latents, axis=0)
    labels = np.concatenate(labels, axis=0)

    latents = np.nan_to_num(latents, nan=0.0, posinf=0.0, neginf=0.0)
    return latents, labels


def run_kmeans(latents, n_clusters=10):
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    return km.fit_predict(latents)


def run_agglomerative(latents, n_clusters=10):
    agg = AgglomerativeClustering(n_clusters=n_clusters)
    return agg.fit_predict(latents)


def run_dbscan(latents, eps=0.5, min_samples=5):
    db = DBSCAN(eps=eps, min_samples=min_samples)
    return db.fit_predict(latents)
