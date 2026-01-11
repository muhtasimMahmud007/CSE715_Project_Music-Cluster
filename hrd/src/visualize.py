import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import umap


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_2d(points2d, labels, title, out_path):
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=points2d[:, 0], y=points2d[:, 1], hue=labels, palette="tab10", s=14, linewidth=0)
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def embed_tsne(X, seed=42):
    return TSNE(n_components=2, random_state=seed).fit_transform(X)


def embed_umap(X, seed=42):
    return umap.UMAP(n_components=2, random_state=seed, n_jobs=1).fit_transform(X)
