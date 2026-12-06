"""
分布式 LLM 因果效应估计原型系统 —— 核心引擎

流程（对应技术路线）：
  1) LLM 特征提取：使用 COAT 框架产出的特征文件作为 X（LLM 编码后的协变量）
  2) 随机矩阵降维：DistributedJLController / SparseRandomProjection（Achlioptas 稀疏投影）
  3) 分布式优化求解器：各节点仅上传充分统计量 (A_i, b_i, n_i, rss_i)，
     中心聚合后一次求解全局 OLS，得到处理效应 ATE 与置信区间。

本模块复用仓库根目录下的算法实现，保证原型与实验脚本一致。
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# 让原型目录能够直接复用仓库根目录下的算法模块
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from random_projection import SparseRandomProjection  # noqa: E402
from distributed_jl import DistributedJLController  # noqa: E402
from distributed_linear_regression import DistributedLinearRegression  # noqa: E402

DATA_DIR = ROOT / "AppleGastronome"

# 数据集注册表：raw_path 提供 (t, y)，feature_path 提供 LLM/COAT 特征 X
DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "applegastronome": {
        "name": "AppleGastronome",
        "desc": "苹果品鉴基准：recmd 为处理变量，score 为结果变量，两侧特征由 COAT + LLM 抽取",
        "raw_path": str(DATA_DIR / "Apple_Gastronome_AG7_v20240513.xlsx"),
        "feature_path": str(
            DATA_DIR
            / "Apple_Gastronome_AG7_v20240513_colab_annoation_2024_05_16_1422_hk_Mixtral_GPT-3.5-Turbo_iter1.xlsx"
        ),
        "default_treatment": "recmd",
        "default_outcome": "score",
        "treatment_index": 1,  # 设计矩阵 [t, X'] 前补截距列 -> t 位于下标 1
    }
}


def _numeric_frame(path: str) -> Tuple[pd.DataFrame, List[str]]:
    """读取 Excel / CSV 并返回 (数据帧, 数值列)。CSV 用作兜底。"""
    if path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)
    cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not cols:
        df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        cols = df.columns.tolist()
    return df, cols


def list_datasets() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for did, meta in DATASET_REGISTRY.items():
        item: Dict[str, Any] = {
            "id": did,
            "name": meta["name"],
            "desc": meta.get("desc", ""),
            "default_treatment": meta["default_treatment"],
            "default_outcome": meta["default_outcome"],
        }
        try:
            df, _ = _numeric_frame(meta["raw_path"])
            item["n_rows"] = int(len(df))
            item["columns"] = df.columns.tolist()
            item["numeric_columns"] = df.select_dtypes(include=[np.number]).columns.tolist()
        except Exception as exc:  # pragma: no cover - 数据缺失时的提示
            item["error"] = f"读取原始数据失败: {exc}"
        try:
            df_feat, feat_cols = _numeric_frame(meta["feature_path"])
            item["llm_features"] = feat_cols
            item["llm_feature_dim"] = len(feat_cols)
        except Exception as exc:  # pragma: no cover
            item["llm_features"] = []
            item["llm_feature_dim"] = 0
            item.setdefault("error", f"读取 LLM 特征失败: {exc}")
        out.append(item)
    return out


def _load_data(
    dataset_id: str,
    treatment: Optional[str],
    outcome: Optional[str],
    feature_source: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], str, str]:
    if dataset_id not in DATASET_REGISTRY:
        raise ValueError(f"未知数据集: {dataset_id}")
    meta = DATASET_REGISTRY[dataset_id]

    df_raw, _ = _numeric_frame(meta["raw_path"])
    treatment = treatment or meta["default_treatment"]
    outcome = outcome or meta["default_outcome"]

    if treatment not in df_raw.columns:
        raise ValueError(f"处理变量列不存在: {treatment}")
    if outcome not in df_raw.columns:
        raise ValueError(f"结果变量列不存在: {outcome}")

    t = pd.to_numeric(df_raw[treatment], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y = pd.to_numeric(df_raw[outcome], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    if feature_source == "raw":
        drop = {treatment, outcome}
        cols = [c for c in df_raw.select_dtypes(include=[np.number]).columns if c not in drop]
        X = df_raw[cols].to_numpy(dtype=float)
        feature_names = cols
    else:  # coat / llm 特征
        df_feat, cols = _numeric_frame(meta["feature_path"])
        X = df_feat[cols].to_numpy(dtype=float)
        feature_names = cols

    n = int(min(len(X), len(t), len(y)))
    if n == 0:
        raise ValueError("数据为空，无法执行流程")
    return X[:n], t[:n], y[:n], feature_names, treatment, outcome


def _jl_metrics(
    X: np.ndarray,
    X_reduced: np.ndarray,
    seed: int,
    max_samples: int = 100,
    max_scatter: int = 400,
) -> Dict[str, Any]:
    """计算随机投影的距离保持性指标（用于可视化验证 JL 引理）。"""
    rng = np.random.default_rng(seed)
    n_use = min(len(X), max_samples)
    if n_use < 2:
        return {"n_pairs": 0, "mean_distortion": 0.0, "max_distortion": 0.0,
                "scatter": {"orig": [], "reduced": []},
                "histogram": {"edges": [], "counts": []}}

    idx = rng.choice(len(X), size=n_use, replace=False)
    Xs, Xrs = X[idx], X_reduced[idx]

    d_orig: List[float] = []
    d_red: List[float] = []
    for i in range(n_use):
        for j in range(i + 1, n_use):
            d_orig.append(float(np.linalg.norm(Xs[i] - Xs[j])))
            d_red.append(float(np.linalg.norm(Xrs[i] - Xrs[j])))
    do = np.asarray(d_orig)
    dr = np.asarray(d_red)
    distortion = np.abs(dr - do) / (do + 1e-12)

    m = min(max_scatter, len(do))
    sidx = rng.choice(len(do), size=m, replace=False) if m > 0 else np.array([], dtype=int)
    counts, edges = np.histogram(distortion, bins=20)
    return {
        "n_pairs": int(len(do)),
        "mean_distortion": float(distortion.mean()),
        "max_distortion": float(distortion.max()),
        "scatter": {
            "orig": [float(v) for v in do[sidx]],
            "reduced": [float(v) for v in dr[sidx]],
        },
        "histogram": {
            "edges": [float(e) for e in edges],
            "counts": [int(c) for c in counts],
        },
    }


def run_pipeline(config: Dict[str, Any]) -> Dict[str, Any]:
    """执行一次完整的分布式因果效应估计流程，返回可视化所需的结构化结果。"""
    dataset_id = config.get("dataset", "applegastronome")
    if dataset_id not in DATASET_REGISTRY:
        raise ValueError(f"未知数据集: {dataset_id}")
    meta = DATASET_REGISTRY[dataset_id]

    num_nodes = int(config.get("num_nodes", 4))
    target_dim = int(config.get("target_dim", 3))
    seed = int(config.get("seed", 42))
    feature_source = config.get("feature_source", "coat")

    X, t, y, feature_names, treatment, outcome = _load_data(
        dataset_id, config.get("treatment"), config.get("outcome"), feature_source
    )
    n_total, original_dim = X.shape
    if original_dim < 1:
        raise ValueError("特征维度为 0，无法执行降维")
    target_dim = int(max(1, min(target_dim, original_dim)))
    num_nodes = int(max(1, min(num_nodes, n_total)))

    shards = np.array_split(np.arange(n_total), num_nodes)

    nodes: List[Dict[str, Any]] = []
    node_stats: List[Tuple[np.ndarray, np.ndarray, int]] = []
    central_design: List[np.ndarray] = []
    central_y: List[np.ndarray] = []
    rss_total = 0.0

    for node_id, idx in enumerate(shards):
        X_node, t_node, y_node = X[idx], t[idx], y[idx]

        # (2) 随机矩阵降维：各节点使用相同 seed -> 同一投影矩阵（协调一致）
        controller = DistributedJLController(
            n_original_dim=original_dim, n_target_dim=target_dim, seed=seed, method="sparse"
        )
        P = controller.generate_projection_matrix()
        X_reduced = X_node @ (P.toarray() if hasattr(P, "toarray") else P)

        # 设计矩阵：[t, X']
        X_design = np.column_stack([t_node.reshape(-1, 1), X_reduced]).astype(float)

        # (3) 本地充分统计量
        dlr = DistributedLinearRegression(fit_intercept=True)
        A_i, b_i, n_i = dlr.compute_local_statistics(X_design, y_node)

        Xa = dlr._augment_intercept(X_design)
        coef_i, *_ = np.linalg.lstsq(Xa, y_node, rcond=None)
        rss_i = float(np.sum((y_node - Xa @ coef_i) ** 2))
        rss_total += rss_i

        node_stats.append((A_i, b_i, n_i))
        central_design.append(X_design)
        central_y.append(y_node)
        nodes.append(
            {
                "node_id": node_id,
                "n": int(n_i),
                "rss": rss_i,
                "matrix_hash": controller.matrix_hash[:12],
            }
        )

    # 中心端：聚合充分统计量并一次性求解全局模型
    global_model = DistributedLinearRegression(fit_intercept=True)
    global_model.fit(stats_list=node_stats)

    treatment_index = int(meta.get("treatment_index", 1))
    causal = global_model.estimate_causal_effect(treatment_index=treatment_index)
    var = global_model.estimate_variance(rss_total)

    coefs = np.asarray(global_model.coef_, dtype=float)
    ses = np.asarray(var["standard_errors"], dtype=float)
    cis = np.asarray(var["confidence_intervals_95"], dtype=float)

    coef_names = ["(截距)", treatment] + [f"jl_{i + 1}" for i in range(target_dim)]
    coefficients = [
        {
            "name": coef_names[i] if i < len(coef_names) else f"x{i}",
            "coef": float(coefs[i]),
            "se": float(ses[i]),
            "ci_lower": float(cis[i, 0]),
            "ci_upper": float(cis[i, 1]),
        }
        for i in range(len(coefs))
    ]

    # 集中式 OLS 校验（分布式结果应与之一致）
    X_all = np.vstack(central_design)
    y_all = np.concatenate(central_y)
    Xa_all = np.column_stack([np.ones((len(y_all), 1)), X_all])
    coef_central, *_ = np.linalg.lstsq(Xa_all, y_all, rcond=None)
    central_ate = float(coef_central[treatment_index])

    y_mean = float(np.mean(y_all))
    tss = float(np.sum((y_all - y_mean) ** 2))
    r2 = float(1.0 - rss_total / tss) if tss > 0 else 0.0
    dof = max(1, int(n_total - len(coefs)))
    sigma2 = float(rss_total / dof)

    # JL 距离保持性（用全量数据，与节点 seed 一致）
    proj = DistributedJLController(
        n_original_dim=original_dim, n_target_dim=target_dim, seed=seed, method="sparse"
    )
    P_full = proj.generate_projection_matrix()
    Xr_full = X @ (P_full.toarray() if hasattr(P_full, "toarray") else P_full)
    jl = _jl_metrics(X, Xr_full, seed)

    ate = float(causal["treatment_effect"])
    return {
        "run_id": uuid.uuid4().hex[:12],
        "config": {
            "dataset": dataset_id,
            "dataset_name": meta["name"],
            "treatment": treatment,
            "outcome": outcome,
            "feature_source": feature_source,
            "num_nodes": num_nodes,
            "target_dim": target_dim,
            "seed": seed,
        },
        "summary": {
            "n_samples": int(n_total),
            "num_nodes": num_nodes,
            "original_dim": int(original_dim),
            "target_dim": target_dim,
            "n_design_features": int(len(coefs)),
            "ate": ate,
            "se": float(ses[treatment_index]),
            "ci_lower": float(cis[treatment_index, 0]),
            "ci_upper": float(cis[treatment_index, 1]),
            "centralized_ate": central_ate,
            "coef_error": float(abs(ate - central_ate)),
            "r2": r2,
            "rss": float(rss_total),
            "sigma2": sigma2,
        },
        "nodes": nodes,
        "coefficients": coefficients,
        "jl": jl,
        "feature_names": feature_names,
        # 序列化后的“分布式优化求解器”状态（A_global, b_global, coef...）
        "solver": json.loads(global_model.to_json()),
    }
