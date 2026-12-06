import numpy as np
import json
from typing import Dict, List, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DistributedLinearRegression:
    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept
        self.coef_ = None
        self.n_features_in_ = None
        self.n_samples_ = 0
        self.A_global = None
        self.b_global = None

    def _augment_intercept(self, X: np.ndarray) -> np.ndarray:
        if not self.fit_intercept:
            return X
        n = X.shape[0]
        ones = np.ones((n, 1), dtype=float)
        return np.concatenate([ones, X], axis=1)

    def compute_local_statistics(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        X = self._augment_intercept(X)
        n_i = int(X.shape[0])
        A_i = X.T @ X
        b_i = X.T @ y
        return A_i, b_i, n_i

    def aggregate_statistics(self, stats_list: List[Tuple[np.ndarray, np.ndarray, int]]) -> None:
        if not stats_list:
            raise ValueError("统计量列表为空")
        self.A_global = np.zeros_like(stats_list[0][0])
        self.b_global = np.zeros_like(stats_list[0][1])
        self.n_samples_ = 0
        for A_i, b_i, n_i in stats_list:
            self.A_global += A_i
            self.b_global += b_i
            self.n_samples_ += n_i
        logger.info(f"聚合完成：总样本数 = {self.n_samples_}, 全局矩阵形状 = {self.A_global.shape}")

    def fit(self, stats_list: List[Tuple[np.ndarray, np.ndarray, int]] = None, 
            A_global: np.ndarray = None, b_global: np.ndarray = None, n_samples: int = None) -> 'DistributedLinearRegression':
        if stats_list is not None:
            self.aggregate_statistics(stats_list)
        elif A_global is not None and b_global is not None:
            self.A_global = A_global
            self.b_global = b_global
            self.n_samples_ = n_samples if n_samples is not None else 0
        else:
            raise ValueError("必须提供 stats_list 或 (A_global, b_global)")
        try:
            self.coef_ = np.linalg.solve(self.A_global, self.b_global)
        except np.linalg.LinAlgError:
            logger.warning("A_global 矩阵奇异或接近奇异，使用最小二乘解 (np.linalg.lstsq)。")
            self.coef_, _, _, _ = np.linalg.lstsq(self.A_global, self.b_global, rcond=None)
        self.n_features_in_ = self.coef_.shape[0] - (1 if self.fit_intercept else 0)
        logger.info(f"模型拟合完成。系数维度: {self.coef_.shape}")
        return self

    def estimate_causal_effect(self, treatment_index: int = 0) -> Dict[str, Any]:
        if self.coef_ is None:
            raise ValueError("模型尚未拟合，请先调用 fit() 方法。")
        theta_t = self.coef_[treatment_index]
        result = {
            'treatment_effect': theta_t,
            'coefficients': self.coef_,
            'n_samples': self.n_samples_,
            'n_features': self.n_features_in_
        }
        return result

    def estimate_variance(self, rss_global: float) -> Dict[str, np.ndarray]:
        if self.A_global is None or self.coef_ is None:
            raise ValueError("需要先拟合模型并获得 A_global。")
        sigma_squared = rss_global / (self.n_samples_ - self.coef_.shape[0])
        try:
            A_inv = np.linalg.inv(self.A_global)
        except np.linalg.LinAlgError:
            A_inv = np.linalg.pinv(self.A_global)
        cov_matrix = sigma_squared * A_inv
        std_errors = np.sqrt(np.diag(cov_matrix))
        z = 1.96
        ci_lower = self.coef_ - z * std_errors
        ci_upper = self.coef_ + z * std_errors
        return {
            'covariance_matrix': cov_matrix,
            'standard_errors': std_errors,
            'confidence_intervals_95': np.column_stack((ci_lower, ci_upper))
        }

    def to_json(self) -> str:
        model_state = {
            'A_global': self.A_global.tolist() if self.A_global is not None else None,
            'b_global': self.b_global.tolist() if self.b_global is not None else None,
            'coefficients': self.coef_.tolist() if self.coef_ is not None else None,
            'n_samples': self.n_samples_,
            'n_features': self.n_features_in_,
            'fit_intercept': self.fit_intercept
        }
        return json.dumps(model_state, ensure_ascii=False)

    @classmethod
    def from_json(cls, json_str: str) -> 'DistributedLinearRegression':
        model_state = json.loads(json_str)
        model = cls(fit_intercept=bool(model_state.get('fit_intercept', True)))
        model.A_global = np.array(model_state['A_global']) if model_state['A_global'] else None
        model.b_global = np.array(model_state['b_global']) if model_state['b_global'] else None
        model.coef_ = np.array(model_state['coefficients']) if model_state['coefficients'] else None
        model.n_samples_ = int(model_state['n_samples'])
        model.n_features_in_ = int(model_state['n_features'])
        return model
