import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


def pca_kmeans(X, n_components=32, n_clusters=10, seed=42):
    X = np.asarray(X)
    Xp = PCA(n_components=n_components, random_state=seed).fit_transform(X)
    pred = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(Xp)
    return Xp, pred


def kmeans_raw(X, n_clusters=10, seed=42):
    X = np.asarray(X)
    pred = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(X)
    return pred
