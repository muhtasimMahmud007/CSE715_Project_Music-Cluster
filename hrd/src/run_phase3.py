import os
import argparse
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA

from dataset import GTZANLogMelDataset
from extract_latents import extract_latents
from evaluation import evaluate_clustering
from visualize import ensure_dir, embed_tsne, embed_umap, plot_2d


def flatten_raw_features(data_root, batch_size=64):
    import torch
    from torch.utils.data import DataLoader

    ds = GTZANLogMelDataset(data_root)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)

    X, y = [], []
    for x, yy, _ in dl:
        X.append(x.view(x.size(0), -1).numpy())
        y.append(yy.numpy())

    X = np.concatenate(X, axis=0)
    y = np.concatenate(y, axis=0)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


def best_dbscan(X, y_true, eps_list, min_samples_list):
    best = None
    best_item = None
    for eps in eps_list:
        for ms in min_samples_list:
            pred = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            m = evaluate_clustering(X, pred, y_true, ignore_noise=True)
            score = m.get("silhouette", np.nan)
            if np.isnan(score):
                score = -m.get("noise_frac", 1.0)
            if best is None or score > best:
                best = score
                best_item = (pred, m, eps, ms)
    return best_item


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--beta_ckpt", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="results/phase3_out_audio_only")
    p.add_argument("--n_clusters", type=int, default=10)
    args = p.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, args.out_dir)
    ensure_dir(out_dir)

    # Baseline features
    X_raw, y_true = flatten_raw_features(args.data_root)

    # Beta-VAE latents
    Z, y_lat = extract_latents(args.beta_ckpt, args.data_root)
    assert (y_true == y_lat).all()

    rows = []

    # --- Baselines ---
    Xp = PCA(n_components=32, random_state=42).fit_transform(X_raw)

    pred = KMeans(n_clusters=args.n_clusters, random_state=42, n_init=10).fit_predict(Xp)
    rows.append({"space": "pca_raw", "model": "pca", "clusterer": "kmeans", **evaluate_clustering(Xp, pred, y_true, ignore_noise=False)})

    pred = AgglomerativeClustering(n_clusters=args.n_clusters).fit_predict(Xp)
    rows.append({"space": "pca_raw", "model": "pca", "clusterer": "agglomerative", **evaluate_clustering(Xp, pred, y_true, ignore_noise=False)})

    best = best_dbscan(Xp, y_true, eps_list=[0.5,0.8,1.0,1.5,2.0,3.0,5.0], min_samples_list=[3,5,8,12])
    if best is not None:
        pred, m, eps, ms = best
        rows.append({"space": "pca_raw", "model": "pca", "clusterer": f"dbscan_eps{eps}_ms{ms}", **m})

    # --- Beta-VAE latent clustering ---
    pred = KMeans(n_clusters=args.n_clusters, random_state=42, n_init=10).fit_predict(Z)
    rows.append({"space": "latent", "model": "beta_vae", "clusterer": "kmeans", **evaluate_clustering(Z, pred, y_true, ignore_noise=False)})

    pred = AgglomerativeClustering(n_clusters=args.n_clusters).fit_predict(Z)
    rows.append({"space": "latent", "model": "beta_vae", "clusterer": "agglomerative", **evaluate_clustering(Z, pred, y_true, ignore_noise=False)})

    best = best_dbscan(Z, y_true, eps_list=[0.3,0.5,0.7,1.0,1.5,2.0], min_samples_list=[3,5,8,12])
    if best is not None:
        pred, m, eps, ms = best
        rows.append({"space": "latent", "model": "beta_vae", "clusterer": f"dbscan_eps{eps}_ms{ms}", **m})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "phase3_metrics.csv"), index=False)
    print(df)

    # Plots (latent)
    tsne = embed_tsne(Z)
    plot_2d(tsne, KMeans(n_clusters=args.n_clusters, random_state=42, n_init=10).fit_predict(Z),
            "Beta-VAE latent t-SNE (KMeans clusters)", os.path.join(out_dir, "beta_vae_tsne_clusters.png"))

    um = embed_umap(Z)
    plot_2d(um, y_true, "Beta-VAE latent UMAP (true genres)", os.path.join(out_dir, "beta_vae_umap_genres.png"))


if __name__ == "__main__":
    main()
