import numpy as np
from sklearn.neighbors import NearestNeighbors
from distances import cosine_distance, euclidean_distance

EPS = 1e-5

_METRICS = {
    'euclidean': euclidean_distance,
    'cosine': cosine_distance,
}
_SKLEARN_STRATEGIES = ('brute', 'kd_tree', 'ball_tree')


def _to_dense(X):
    if hasattr(X, 'toarray'):
        return X.toarray()
    return np.asarray(X)


class KNNClassifier:
    def __init__(self, k=5, strategy='my_own', metric='euclidean',
                 weights=False, test_block_size=500):
        
        if strategy not in ('my_own',) + _SKLEARN_STRATEGIES:
            raise ValueError('Unknown strategy: {}'.format(strategy))
        if metric not in _METRICS:
            raise ValueError('Unknown metric: {}'.format(metric))
        self.k = k
        self.strategy = strategy
        self.metric = metric
        self.weights = weights
        self.test_block_size = test_block_size

    def fit(self, X, y):
        self._X = _to_dense(X)
        y = np.asarray(y)
        self.classes_, self._y_idx = np.unique(y, return_inverse=True)
        if self.strategy != 'my_own':
            self._nn = NearestNeighbors(
                n_neighbors=self.k,
                algorithm=self.strategy,
                metric=self.metric,
            )
            self._nn.fit(self._X)
        return self

    def _kneighbors_block(self, X):
        if self.strategy != 'my_own':
            return self._nn.kneighbors(X, n_neighbors=self.k, return_distance=True)
        dist = _METRICS[self.metric](X, self._X)
        k = min(self.k, dist.shape[1])
        if k < dist.shape[1]:
            idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
        else:
            idx = np.tile(np.arange(dist.shape[1]), (dist.shape[0], 1))
        part = np.take_along_axis(dist, idx, axis=1)
        order = np.argsort(part, axis=1, kind='stable')
        idx = np.take_along_axis(idx, order, axis=1)
        part = np.take_along_axis(part, order, axis=1)
        return part, idx

    def find_kneighbors(self, X, return_distance=True):
        n = X.shape[0]
        dist_blocks, idx_blocks = [], []
        for start in range(0, n, self.test_block_size):
            block = _to_dense(X[start:start + self.test_block_size])
            dist, idx = self._kneighbors_block(block)
            dist_blocks.append(dist)
            idx_blocks.append(idx)
        distances = np.vstack(dist_blocks)
        indices = np.vstack(idx_blocks)
        if return_distance:
            return distances, indices
        return indices

    def _predict_multi(self, distances, indices, k_list):
        n = indices.shape[0]
        rows = np.arange(n)
        labels = self._y_idx[indices]
        if self.weights:
            votes_w = 1.0 / (distances + EPS)
        else:
            votes_w = np.ones(distances.shape)
        votes = np.zeros((n, len(self.classes_)))
        k_set = set(k_list)
        result = {}
        for j in range(max(k_list)):
            votes[rows, labels[:, j]] += votes_w[:, j]
            if j + 1 in k_set:
                result[j + 1] = self.classes_[np.argmax(votes, axis=1)]
        return result

    def predict(self, X):
        distances, indices = self.find_kneighbors(X, return_distance=True)
        return self._predict_multi(distances, indices, [self.k])[self.k]
