import numpy as np
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)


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

    noise_mask = (labels_pred == -1)
    noise_frac = float(np.mean(noise_mask)) if len(labels_pred) else np.nan

    if ignore_noise:
        keep = ~noise_mask
        X_eval = X[keep]
        y_pred = labels_pred[keep]
        y_true = None if labels_true is None else np.asarray(labels_true)[keep]
    else:
        X_eval = X
        y_pred = labels_pred
        y_true = None if labels_true is None else np.asarray(labels_true)

    res = {
        "noise_frac": noise_frac,
        "n_eval": int(len(y_pred)),
        "n_clusters_eval": int(len(np.unique(y_pred))) if len(y_pred) else 0,
    }

    if len(y_pred) == 0:
        res.update({"silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan})
        if y_true is not None:
            res.update({"ari": np.nan, "nmi": np.nan, "purity": np.nan})
        return res

    uniq = np.unique(y_pred)
    if len(uniq) < 2 or len(uniq) >= len(y_pred):
        res.update({"silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan})
    else:
        res["silhouette"] = float(silhouette_score(X_eval, y_pred))
        res["calinski_harabasz"] = float(calinski_harabasz_score(X_eval, y_pred))
        res["davies_bouldin"] = float(davies_bouldin_score(X_eval, y_pred))

    if y_true is not None:
        res["ari"] = float(adjusted_rand_score(y_true, y_pred))
        res["nmi"] = float(normalized_mutual_info_score(y_true, y_pred))
        res["purity"] = float(cluster_purity(y_true, y_pred))

    return res
