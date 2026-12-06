import numpy as np
try:
    from scipy import sparse  # type: ignore
    _SCIPY_AVAILABLE = True
except Exception:
    _SCIPY_AVAILABLE = False


class SparseRandomProjection:
    """
    Achlioptas (2003) sparse random projection
    """

    def __init__(self, n_components=500, density="auto", random_state=None):
        """
        Args:
            n_components: target dimensionality
            density: 'auto' -> 1/sqrt(k), else a float in (0,1]
            random_state: seed for reproducibility
        """
        self.n_components = int(n_components)
        self.density = density
        self.random_state = random_state
        self.projection_matrix_ = None

    def _rng(self):
        return np.random.default_rng(self.random_state)

    def _compute_density(self):
        if self.density == "auto":
            return 1.0 / np.sqrt(self.n_components)
        return float(self.density)

    def _generate_sparse_matrix(self, n_features):
        rng = self._rng()
        density = self._compute_density()
        density = max(min(density, 1.0), 1e-12)
        n_components = self.n_components

        if _SCIPY_AVAILABLE:
            indptr = [0]
            indices = []
            data = []
            p_nonzero = density
            scale = 1.0 / np.sqrt(density * n_components)
            for _ in range(n_components):
                count = rng.binomial(n_features, p_nonzero)
                if count > 0:
                    rows = rng.choice(n_features, size=count, replace=False)
                    signs = rng.choice([-1.0, 1.0], size=count)
                    indices.extend(rows.tolist())
                    data.extend((signs * scale).tolist())
                indptr.append(len(indices))
            self.projection_matrix_ = sparse.csc_matrix(
                (np.array(data), np.array(indices), np.array(indptr)),
                shape=(n_features, n_components),
            ).tocsr()
            return self.projection_matrix_
        else:
            P = np.zeros((n_features, n_components), dtype=np.float64)
            scale = 1.0 / np.sqrt(density * n_components)
            p_nonzero = density
            for j in range(n_components):
                count = rng.binomial(n_features, p_nonzero)
                if count > 0:
                    rows = rng.choice(n_features, size=count, replace=False)
                    signs = rng.choice([-1.0, 1.0], size=count)
                    P[rows, j] = signs * scale
            self.projection_matrix_ = P
            return self.projection_matrix_

    def fit_transform(self, X):
        n_features = int(X.shape[1])
        P = self._generate_sparse_matrix(n_features)
        return self._do_transform(X, P)

    def transform(self, X):
        if self.projection_matrix_ is None:
            raise ValueError("projection_matrix_ is not initialized")
        return self._do_transform(X, self.projection_matrix_)

    def _do_transform(self, X, P):
        # 确保 X 是 dense numpy array
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X)

        if _SCIPY_AVAILABLE and sparse.issparse(P):
            # X 是 dense, P 是 sparse
            # 使用 P.transpose().dot(X.transpose()).transpose() 或者直接 X @ P
            try:
                Y = P.__rmatmul__(X)
            except:
                try:
                    Y = X @ P
                except:
                    Y = X @ P.toarray()
        else:
            Y = X @ P

        if hasattr(Y, "toarray"):
            Y = Y.toarray()
        
        # 彻底确保 Y 是 dense numpy array
        if not isinstance(Y, np.ndarray):
            Y = np.asarray(Y)
            
        return Y.astype(float)
