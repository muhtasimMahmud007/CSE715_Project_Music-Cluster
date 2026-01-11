import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.manifold import TSNE
import umap

from clustering import extract_latents, extract_features, run_kmeans
from evaluation import evaluate_clustering, pca_kmeans_baseline


def visualize_2d(X2d, labels, title, out_path):
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=X2d[:, 0],
        y=X2d[:, 1],
        hue=labels,
        palette="tab10",
        s=15,
        linewidth=0,
        legend=True
    )
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    data_root = r"C:\715\data\genres"
    ckpt = "results/vae_basic/vae_final.pt"
    out_dir = "results/latent_visualization"
    os.makedirs(out_dir, exist_ok=True)

    # 1) Raw MFCC features for baseline (PCA + KMeans)
    X_raw, labels_true = extract_features(data_root=data_root, batch_size=64)

    # 2) VAE latents for VAE+KMeans
    latents, labels_true2 = extract_latents(
        model_ckpt=ckpt,
        data_root=data_root,
        latent_dim=32,
        batch_size=64
    )
    assert (labels_true == labels_true2).all()

    preds_km = run_kmeans(latents, n_clusters=10)
    metrics_vae = evaluate_clustering(latents, preds_km, labels_true)
    print("VAE + KMeans:", metrics_vae)

    # Baseline must run on original features (not latents)
    metrics_pca, preds_pca, X_pca = pca_kmeans_baseline(
        X_raw,
        n_components=16,
        n_clusters=10,
        labels_true=labels_true
    )
    print("PCA(MFCC) + KMeans:", metrics_pca)

    df = pd.DataFrame([
        {"method": "vae_kmeans", **metrics_vae},
        {"method": "pca_mfcc_kmeans", **metrics_pca},
    ])
    df.to_csv(os.path.join(out_dir, "clustering_metrics.csv"), index=False)

    tsne2d = TSNE(n_components=2, random_state=42).fit_transform(latents)
    visualize_2d(
        tsne2d,
        preds_km,
        "VAE latent t-SNE (clusters)",
        os.path.join(out_dir, "vae_tsne_clusters.png")
    )

    reducer = umap.UMAP(n_components=2, random_state=42)
    umap2d = reducer.fit_transform(latents)
    visualize_2d(
        umap2d,
        labels_true,
        "VAE latent UMAP (genres)",
        os.path.join(out_dir, "vae_umap_genres.png")
    )


if __name__ == "__main__":
    main()
