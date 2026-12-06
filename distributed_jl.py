import numpy as np
import json
import hashlib
try:
    from scipy import sparse  # type: ignore
    _SCIPY_AVAILABLE = True
except Exception:
    _SCIPY_AVAILABLE = False

from random_projection import SparseRandomProjection


class DistributedJLController:
    def __init__(self, n_original_dim: int, n_target_dim: int, seed: int = 42, method: str = "sparse"):
        self.n_original_dim = int(n_original_dim)
        self.n_target_dim = int(n_target_dim)
        self.seed = int(seed)
        self.method = method
        self.projection_matrix = None
        self.matrix_hash = None

    def generate_projection_matrix(self):
        if self.method == "sparse":
            projector = SparseRandomProjection(
                n_components=self.n_target_dim,
                density="auto",
                random_state=self.seed,
            )
            dummy_X = np.eye(self.n_original_dim)
            projector.fit_transform(dummy_X)
            self.projection_matrix = projector.projection_matrix_
        else:
            rng = np.random.default_rng(self.seed)
            self.projection_matrix = rng.standard_normal(
                (self.n_original_dim, self.n_target_dim)
            ) / np.sqrt(self.n_target_dim)
        self.matrix_hash = self._calculate_matrix_hash()
        return self.projection_matrix

    def _calculate_matrix_hash(self):
        P = self.projection_matrix
        if _SCIPY_AVAILABLE and hasattr(P, "data"):
            data = (P.indices.tobytes() + P.indptr.tobytes() + P.data.tobytes() + 
                    np.array(P.shape).tobytes() + str(P.dtype).encode())
        else:
            data = P.tobytes() + np.array(P.shape).tobytes() + str(P.dtype).encode()
        return hashlib.sha256(data).hexdigest()

    def verify_node_matrix(self, node_hash: str) -> bool:
        return node_hash == self.matrix_hash

    def save_matrix(self, filepath: str):
        if self.projection_matrix is None:
            self.generate_projection_matrix()
        P = self.projection_matrix
        if _SCIPY_AVAILABLE and hasattr(P, "data"):
            sparse.save_npz(filepath + ".npz", P)
            ext = ".npz"
        else:
            np.save(filepath + ".npy", P)
            ext = ".npy"
        metadata = {
            "n_original_dim": self.n_original_dim,
            "n_target_dim": self.n_target_dim,
            "seed": self.seed,
            "method": self.method,
            "matrix_hash": self.matrix_hash,
            "payload_ext": ext,
        }
        with open(filepath + ".meta", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False)

    def load_matrix(self, filepath: str):
        if filepath.endswith(".npz"):
            self.projection_matrix = sparse.load_npz(filepath) if _SCIPY_AVAILABLE else None
            if self.projection_matrix is None:
                raise RuntimeError("SciPy not available to load .npz")
            base = filepath[:-4]
        else:
            self.projection_matrix = np.load(filepath, allow_pickle=False)
            base = filepath[:-4] if filepath.endswith(".npy") else filepath
        with open(base + ".meta", "r", encoding="utf-8") as f:
            metadata = json.load(f)
        self.n_original_dim = int(metadata["n_original_dim"])
        self.n_target_dim = int(metadata["n_target_dim"])
        self.seed = int(metadata["seed"])
        self.method = metadata["method"]
        self.matrix_hash = metadata["matrix_hash"]
