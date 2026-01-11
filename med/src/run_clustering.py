import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.manifold import TSNE
import umap

from clustering import (
    extract_features,
    extract_latents,
    run_kmeans,
    run_agglomerative,
    run_dbscan
)
from evaluation import evaluate_clustering, pca_kmeans_baseline


def visualize_2d(X2d, labels, title, out_path):
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=X2d[:, 0],
        y=X2d[:, 1],
        hue=labels,
        palette="tab10",
        s=14,
        linewidth=0,
        legend=True
    )
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def is_degenerate(A, eps=1e-8):
    A = np.asarray(A)
    return (not np.isfinite(A).all()) or (float(A.std()) < eps)


def latent_debug(Z, name="Z"):
    Z = np.asarray(Z)
    std = Z.std(axis=0)
    print(f"[debug] {name}: shape={Z.shape}, mean_std={std.mean():.6g}, min_std={std.min():.6g}, max_std={std.max():.6g}")
    Zr = np.round(Z, 6)
    nunique = np.unique(Zr, axis=0).shape[0]
    print(f"[debug] {name}: approx_unique_vectors={nunique} / {len(Z)}")


def best_dbscan(X, y_true, eps_list, min_samples_list, tag):
    best = None
    best_row = None
    for eps in eps_list:
        for ms in min_samples_list:
            preds = run_dbscan(X, eps=eps, min_samples=ms)
            metrics = evaluate_clustering(X, preds, y_true, ignore_noise=True)
            row = {
                "space": tag,
                "method": f"dbscan_eps{eps}_ms{ms}",
                **metrics
            }
            # Choose by silhouette if available, else by lowest noise_frac then highest purity
            score = row.get("silhouette", np.nan)
            if np.isnan(score):
                score = -row.get("noise_frac", 1.0)  # prefer less noise
            if best is None or score > best:
                best = score
                best_row = row
    return best_row


def main():
    data_root = r"C:\715\data\genres"
    ckpt = r"results\vae_conv_logmel\vae_final.pt"

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, "results", "phase2_convvae_audioonly")
    os.makedirs(out_dir, exist_ok=True)

    print("[debug] cwd:", os.getcwd())
    print("[debug] out_dir:", out_dir)

    X_raw, y_true = extract_features(data_root=data_root, batch_size=64)
    Z, y_true2 = extract_latents(model_ckpt=ckpt, data_root=data_root, latent_dim=32, batch_size=64)
    assert (y_true == y_true2).all()

    latent_debug(Z, "ConvVAE_mu")

    rows = []

    # Latent space clustering
    preds = run_kmeans(Z, n_clusters=10)
    rows.append({"space": "vae_latent", "method": "kmeans", **evaluate_clustering(Z, preds, y_true, ignore_noise=False)})

    preds = run_agglomerative(Z, n_clusters=10)
    rows.append({"space": "vae_latent", "method": "agglomerative", **evaluate_clustering(Z, preds, y_true, ignore_noise=False)})

    # DBSCAN sweep (latent)
    rows.append(best_dbscan(
        Z, y_true,
        eps_list=[0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
        min_samples_list=[3, 5, 8, 12],
        tag="vae_latent"
    ))

    # PCA baselines on raw features
    metrics_pca_km, preds_pca_km, X_pca = pca_kmeans_baseline(X_raw, n_components=32, n_clusters=10, labels_true=y_true)
    rows.append({"space": "pca_raw", "method": "kmeans", **metrics_pca_km})

    preds_pca_agg = run_agglomerative(X_pca, n_clusters=10)
    rows.append({"space": "pca_raw", "method": "agglomerative", **evaluate_clustering(X_pca, preds_pca_agg, y_true, ignore_noise=False)})

    # DBSCAN sweep (PCA space)
    rows.append(best_dbscan(
        X_pca, y_true,
        eps_list=[0.5, 0.8, 1.0, 1.5, 2.0, 3.0],
        min_samples_list=[3, 5, 8, 12],
        tag="pca_raw"
    ))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "phase2_metrics.csv"), index=False)
    print(df)

    # Plots: latent if possible, PCA always (if possible)
    if not is_degenerate(Z):
        tsne2d = TSNE(n_components=2, random_state=42).fit_transform(Z)
        visualize_2d(tsne2d, run_kmeans(Z, 10), "ConvVAE latent t-SNE (KMeans clusters)", os.path.join(out_dir, "vae_tsne_clusters.png"))

        umap2d = umap.UMAP(n_components=2, random_state=42, n_jobs=1).fit_transform(Z)
        visualize_2d(umap2d, y_true, "ConvVAE latent UMAP (true genres)", os.path.join(out_dir, "vae_umap_genres.png"))

    if not is_degenerate(X_pca):
        tsne2d_pca = TSNE(n_components=2, random_state=42).fit_transform(X_pca)
        visualize_2d(tsne2d_pca, preds_pca_km, "PCA(raw) t-SNE (KMeans clusters)", os.path.join(out_dir, "pca_tsne_clusters.png"))

        umap2d_pca = umap.UMAP(n_components=2, random_state=42, n_jobs=1).fit_transform(X_pca)
        visualize_2d(umap2d_pca, y_true, "PCA(raw) UMAP (true genres)", os.path.join(out_dir, "pca_umap_genres.png"))

    print("[debug] Images saved under:", out_dir)


if __name__ == "__main__":
    main()
