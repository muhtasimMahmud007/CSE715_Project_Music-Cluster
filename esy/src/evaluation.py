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


def cluster_purity(y_true, y_pred, ignore_noise=True):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if ignore_noise:
        mask = (y_pred != -1)
        y_true = y_true[mask]
        y_pred = y_pred[mask]

    if len(y_true) == 0:
        return np.nan

    clusters = np.unique(y_pred)
    correct = 0
    for c in clusters:
        idx = np.where(y_pred == c)[0]
        if len(idx) == 0:
            continue
        majority = np.bincount(y_true[idx]).argmax()
        correct += np.sum(y_true[idx] == majority)
    return correct / len(y_true)


def evaluate_clustering(X, labels_pred, labels_true=None, ignore_noise=True):
    X = np.asarray(X)
    labels_pred = np.asarray(labels_pred)

    if ignore_noise:
        mask = (labels_pred != -1)
        X_eval = X[mask]
        y_pred_eval = labels_pred[mask]
        y_true_eval = None if labels_true is None else np.asarray(labels_true)[mask]
    else:
        X_eval = X
        y_pred_eval = labels_pred
        y_true_eval = None if labels_true is None else np.asarray(labels_true)

    results = {}

    unique_labels = np.unique(y_pred_eval)
    if len(unique_labels) < 2 or len(unique_labels) >= len(y_pred_eval):
        results["silhouette"] = np.nan
        results["calinski_harabasz"] = np.nan
        results["davies_bouldin"] = np.nan
        if y_true_eval is not None:
            results["ari"] = adjusted_rand_score(y_true_eval, y_pred_eval)
            results["nmi"] = normalized_mutual_info_score(y_true_eval, y_pred_eval)
            results["purity"] = cluster_purity(y_true_eval, y_pred_eval, ignore_noise=False)
        return results

    results["silhouette"] = silhouette_score(X_eval, y_pred_eval)
    results["calinski_harabasz"] = calinski_harabasz_score(X_eval, y_pred_eval)
    results["davies_bouldin"] = davies_bouldin_score(X_eval, y_pred_eval)

    if y_true_eval is not None:
        results["ari"] = adjusted_rand_score(y_true_eval, y_pred_eval)
        results["nmi"] = normalized_mutual_info_score(y_true_eval, y_pred_eval)
        results["purity"] = cluster_purity(y_true_eval, y_pred_eval, ignore_noise=False)

    return results


def pca_kmeans_baseline(X, n_components=32, n_clusters=10, labels_true=None):
    X = np.asarray(X)
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    preds = km.fit_predict(X_pca)

    metrics = evaluate_clustering(X_pca, preds, labels_true, ignore_noise=False)
    return metrics, preds, X_pca
