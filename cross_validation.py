import numpy as np
from nearest_neighbors import KNNClassifier


def kfold(n, n_folds=3):
    indices = np.arange(n)
    fold_sizes = np.full(n_folds, n // n_folds, dtype=int)
    fold_sizes[:n % n_folds] += 1
    folds = []
    start = 0
    for size in fold_sizes:
        val_idx = indices[start:start + size]
        train_idx = np.concatenate((indices[:start], indices[start + size:]))
        folds.append((train_idx, val_idx))
        start += size
    return folds


def _accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


_SCORES = {'accuracy': _accuracy}


def knn_cross_val_score(X, y, k_list, score='accuracy', cv=None, **kwargs):
    if score not in _SCORES:
        raise ValueError('Unknown score: {}'.format(score))
    score_fn = _SCORES[score]
    y = np.asarray(y)
    if cv is None:
        cv = kfold(X.shape[0], 3)
    kwargs.pop('k', None)
    k_list = list(k_list)

    result = {k: np.zeros(len(cv)) for k in k_list}
    for fold, (train_idx, val_idx) in enumerate(cv):
        clf = KNNClassifier(k=max(k_list), **kwargs)
        clf.fit(X[train_idx], y[train_idx])
        distances, indices = clf.find_kneighbors(X[val_idx],
                                                 return_distance=True)
        predictions = clf._predict_multi(distances, indices, k_list)
        for k in k_list:
            result[k][fold] = score_fn(y[val_idx], predictions[k])
    return result
