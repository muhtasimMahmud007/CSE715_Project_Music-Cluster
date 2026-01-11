import numpy as np
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


def cluster_purity(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return np.nan

    correct = 0
    for c in np.unique(y_pred):
        idx = np.where(y_pred == c)[0]
        if len(idx) == 0:
            continue
        majority = np.bincount(y_true[idx]).argmax()
        correct += np.sum(y_true[idx] == majority)
    return correct / len(y_true)


def evaluate_clustering(X, labels_pred, labels_true=None, ignore_noise=True):
    X = np.asarray(X)
    labels_pred = np.asarray(labels_pred)

    results = {}

    noise_mask = (labels_pred == -1)
    results["noise_frac"] = float(np.mean(noise_mask)) if len(labels_pred) else np.nan

    if ignore_noise:
        keep = ~noise_mask
        X_eval = X[keep]
        y_pred = labels_pred[keep]
        y_true = None if labels_true is None else np.asarray(labels_true)[keep]
    else:
        X_eval = X
        y_pred = labels_pred
        y_true = None if labels_true is None else np.asarray(labels_true)

    results["n_eval"] = int(len(y_pred))
    results["n_clusters_eval"] = int(len(np.unique(y_pred))) if len(y_pred) else 0

    # All-noise (or nothing left after filtering)
    if len(y_pred) == 0:
        results["silhouette"] = np.nan
        results["calinski_harabasz"] = np.nan
        results["davies_bouldin"] = np.nan
        if y_true is not None:
            results["ari"] = np.nan
            results["nmi"] = np.nan
            results["purity"] = np.nan
        return results

    uniq = np.unique(y_pred)

    # Silhouette defined only when 2..(n_samples-1) clusters exist
    if len(uniq) < 2 or len(uniq) >= len(y_pred):
        results["silhouette"] = np.nan
        results["calinski_harabasz"] = np.nan
        results["davies_bouldin"] = np.nan
    else:
        results["silhouette"] = float(silhouette_score(X_eval, y_pred))
        results["calinski_harabasz"] = float(calinski_harabasz_score(X_eval, y_pred))
        results["davies_bouldin"] = float(davies_bouldin_score(X_eval, y_pred))

    if y_true is not None:
        results["ari"] = float(adjusted_rand_score(y_true, y_pred))
        results["nmi"] = float(normalized_mutual_info_score(y_true, y_pred))
        results["purity"] = float(cluster_purity(y_true, y_pred))

    return results


def pca_transform(X, n_components=32):
    pca = PCA(n_components=n_components, random_state=42)
    return pca.fit_transform(np.asarray(X)), pca


def pca_kmeans_baseline(X, n_components=32, n_clusters=10, labels_true=None):
    X_pca, _ = pca_transform(X, n_components=n_components)
    preds = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(X_pca)
    metrics = evaluate_clustering(X_pca, preds, labels_true, ignore_noise=False)
    return metrics, preds, X_pca
