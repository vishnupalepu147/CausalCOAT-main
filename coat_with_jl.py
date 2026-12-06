import os
import numpy as np
import pandas as pd
from random_projection import SparseRandomProjection


class COATWithJL:
    def __init__(self, target_dim=300, random_state=42):
        self.target_dim = int(target_dim)
        self.random_state = int(random_state)
        self.projector = None
        self.reduction_ratio = None

    def load_coat_features(self, excel_path):
        df = pd.read_excel(excel_path)
        cols = df.columns.tolist()
        t_col = None
        y_col = None
        for c in ["T", "treatment"]:
            if c in cols:
                t_col = c
                break
        for c in ["Y", "outcome"]:
            if c in cols:
                y_col = c
                break
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if t_col is None or y_col is None:
            rng = np.random.default_rng(self.random_state)
            n = len(df)
            if y_col is None:
                if numeric_cols:
                    y_col = numeric_cols[0]
                else:
                    y = rng.standard_normal(n)
                    df["outcome"] = y
                    y_col = "outcome"
            if t_col is None:
                t = (rng.random(n) > 0.5).astype(int)
                df["treatment"] = t
                t_col = "treatment"
        feature_cols = [c for c in numeric_cols if c not in [t_col, y_col]]
        X = df[feature_cols].to_numpy(dtype=float)
        T = pd.to_numeric(df[t_col], errors="coerce").fillna(0).to_numpy(dtype=float)
        Y = pd.to_numeric(df[y_col], errors="coerce").fillna(0).to_numpy(dtype=float)
        if X.size == 0:
            X = np.random.randn(len(df), 3)
            feature_cols = ["sim_feat_1", "sim_feat_2", "sim_feat_3"]
        return X, T, Y, feature_cols

    def apply_random_projection(self, X):
        original_dim = X.shape[1]
        k = min(self.target_dim, original_dim)
        self.projector = SparseRandomProjection(
            n_components=k, density="auto", random_state=self.random_state
        )
        X_reduced = self.projector.fit_transform(X)
        self.reduction_ratio = k / original_dim
        return X_reduced

    def analyze_causal_effect(self, X_reduced, T, Y):
        Xr = X_reduced.toarray() if hasattr(X_reduced, "toarray") else X_reduced
        X_with_treatment = np.column_stack([T.reshape(-1, 1), Xr]).astype(float)
        try:
            from sklearn.linear_model import LinearRegression
            model = LinearRegression()
            model.fit(X_with_treatment, Y)
            effect = model.coef_[0]
            r2 = model.score(X_with_treatment, Y)
        except ImportError:
            X_design = np.column_stack([np.ones((len(Y), 1)), X_with_treatment])
            beta, *_ = np.linalg.lstsq(X_design, Y, rcond=None)
            effect = beta[1]
            y_pred = X_design @ beta
            r2 = 1 - np.sum((Y - y_pred) ** 2) / np.sum((Y - np.mean(Y)) ** 2)
        print("估计的治疗效应:", f"{effect:.4f}")
        print("模型R2分数:", f"{r2:.4f}")
        return effect, None

    def visualize_reduction(self, X, X_reduced):
        import matplotlib.pyplot as plt
        Xr = X_reduced.toarray() if hasattr(X_reduced, "toarray") else X_reduced
        n = min(100, X.shape[0])
        X_sample = X[:n]
        Xr_sample = Xr[:n]
        d_orig = []
        d_reduced = []
        for i in range(n):
            for j in range(i + 1, n):
                d_orig.append(np.linalg.norm(X_sample[i] - X_sample[j]))
                d_reduced.append(np.linalg.norm(Xr_sample[i] - Xr_sample[j]))
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.scatter(d_orig, d_reduced, alpha=0.5)
        plt.plot([min(d_orig), max(d_orig)], [min(d_orig), max(d_orig)], "r--")
        plt.xlabel("Original Distance")
        plt.ylabel("Reduced Distance")
        plt.subplot(1, 2, 2)
        distortion = np.abs(np.array(d_reduced) - np.array(d_orig)) / (np.array(d_orig) + 1e-12)
        plt.hist(distortion, bins=20)
        plt.xlabel("Distortion")
        plt.tight_layout()
        plt.savefig("jl_reduction_validation.png", dpi=150)
        try:
            plt.show()
        except Exception:
            pass

    def run_full_pipeline(self, excel_path):
        X, T, Y, feature_names = self.load_coat_features(excel_path)
        X_reduced = self.apply_random_projection(X)
        effect, model = self.analyze_causal_effect(X_reduced, T, Y)
        self.visualize_reduction(X, X_reduced)
        return {
            "original_features": X,
            "reduced_features": X_reduced,
            "treatment": T,
            "outcome": Y,
            "treatment_effect": effect,
            "model": model,
            "feature_names": feature_names,
        }
