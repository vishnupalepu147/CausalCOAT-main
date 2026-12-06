"""
AppleGastronome 完整分布式实验脚本
1. LLM 提取特征 (COAT iter1 文件)
2. 随机矩阵降维 (JL 投影)
3. 分布式线性回归 (ATE 估计)
"""
import numpy as np
import pandas as pd
import os
import logging
import traceback

# 导入核心工具模块
from coat_with_jl import COATWithJL
from distributed_linear_regression import DistributedLinearRegression
from distributed_jl import DistributedJLController

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 数据路径定义
DATA_DIR = r"d:\CausalCOAT-main\AppleGastronome"
RAW_DATA_PATH = os.path.join(DATA_DIR, "Apple_Gastronome_AG7_v20240513.xlsx")
COAT_FEAT_PATH = os.path.join(DATA_DIR, "Apple_Gastronome_AG7_v20240513_colab_annoation_2024_05_16_1422_hk_Mixtral_GPT-3.5-Turbo_iter1.xlsx")

def simulate_node(node_id: int, num_nodes: int, projection_seed: int = 42):
    """
    模拟单个节点处理其本地数据分片
    """
    logger.info(f"--- 节点 {node_id} 开始处理 ---")
    
    try:
        # 1. 加载数据
        df_raw = pd.read_excel(RAW_DATA_PATH)
        df_feat = pd.read_excel(COAT_FEAT_PATH)
        
        # 确定 T (recmd) 和 Y (score)
        t = pd.to_numeric(df_raw['recmd'], errors='coerce').fillna(0).to_numpy(dtype=float)
        y = pd.to_numeric(df_raw['score'], errors='coerce').fillna(0).to_numpy(dtype=float)
        
        # 获取 COAT 特征 X
        X_raw = df_feat.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        
        if node_id == 0:
            logger.info(f"真实特征列: {df_feat.select_dtypes(include=[np.number]).columns.tolist()}")
            
        # 如果 X_raw 为空（比如特征列还没被正确转换成数值），则需要转换
        if X_raw.shape[1] == 0:
            logger.warning("特征矩阵为空，尝试转换所有列为数值")
            X_raw = df_feat.apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(dtype=float)

    except Exception as e:
        logger.error(f"节点 {node_id} 读取数据失败: {e}")
        logger.error(traceback.format_exc())
        # 生成模拟数据
        n_samples = 50
        n_raw_features = 7
        X_raw = np.random.randn(n_samples, n_raw_features)
        t = np.random.randint(0, 2, n_samples).astype(float)
        y = 0.5 * t + X_raw @ np.random.randn(n_raw_features) + np.random.randn(n_samples)
    
    # 模拟数据分片
    n_total = len(X_raw)
    indices = np.arange(n_total)
    # 每个节点分配一部分数据
    shard_size = n_total // num_nodes
    start_idx = node_id * shard_size
    end_idx = (node_id + 1) * shard_size if node_id < num_nodes - 1 else n_total
    
    node_indices = indices[start_idx:end_idx]
    X_node = X_raw[node_indices]
    t_node = t[node_indices]
    y_node = y[node_indices]
    
    # 2. 随机投影降维
    # 假设目标维度为 3
    n_target_dim = 3
    jl_controller = DistributedJLController(
        n_original_dim=X_node.shape[1],
        n_target_dim=n_target_dim,
        seed=projection_seed,
        method='sparse'
    )
    P = jl_controller.generate_projection_matrix()
    # 应用投影: X' = X * P
    X_reduced = X_node @ P.toarray() if hasattr(P, 'toarray') else X_node @ P
    
    # 3. 计算本地线性回归统计量
    # 构造设计矩阵: [t, X_reduced]
    X_design = np.column_stack([t_node.reshape(-1, 1), X_reduced])
    
    # 使用分布式线性回归模块计算本地统计量
    dlr = DistributedLinearRegression(fit_intercept=True)
    A_i, b_i, n_i = dlr.compute_local_statistics(X_design, y_node)
    
    # 计算本地残差平方和 RSS
    try:
        coef_i = np.linalg.lstsq(dlr._augment_intercept(X_design), y_node, rcond=None)[0]
        y_pred_i = dlr._augment_intercept(X_design) @ coef_i
        rss_i = np.sum((y_node - y_pred_i) ** 2)
    except Exception as e:
        logger.error(f"节点 {node_id} 计算本地统计量失败: {e}")
        logger.error(traceback.format_exc())
        rss_i = 0.0
        
    logger.info(f"节点 {node_id}: 样本数={n_i}, 本地 RSS={rss_i:.4f}")
    return {
        'node_id': node_id,
        'A_i': A_i,
        'b_i': b_i,
        'n_i': n_i,
        'rss_i': rss_i,
        'X_design': X_design,
        'y': y_node
    }

def run_experiment(num_nodes=4):
    """
    运行完整分布式实验流程
    """
    logger.info("="*60)
    logger.info("AppleGastronome 分布式因果推断实验 (COAT + JL + Distributed OLS)")
    logger.info("="*60)
    
    # 模拟各节点并行计算统计量
    node_stats = []
    all_rss = 0.0
    
    # 存储用于集中式验证的数据
    central_X = []
    central_y = []
    
    for i in range(num_nodes):
        res = simulate_node(i, num_nodes)
        node_stats.append((res['A_i'], res['b_i'], res['n_i']))
        all_rss += res['rss_i']
        central_X.append(res['X_design'])
        central_y.append(res['y'])
        
    # 中心端聚合与拟合
    logger.info("\n--- 中心端聚合与拟合 ---")
    dlr_global = DistributedLinearRegression(fit_intercept=True)
    dlr_global.fit(stats_list=node_stats)
    
    # 估计因果效应
    res_causal = dlr_global.estimate_causal_effect(treatment_index=1)
    
    # 估计方差与置信区间
    var_info = dlr_global.estimate_variance(all_rss)
    
    ate = res_causal['treatment_effect']
    se = var_info['standard_errors'][1]  # 对应 t 的标准误
    ci = var_info['confidence_intervals_95'][1] # 对应 t 的置信区间
    
    logger.info(f"\n*** 实验结果摘要 ***")
    logger.info(f"总样本数: {res_causal['n_samples']}")
    logger.info(f"估计处理效应 (ATE): {ate:.6f}")
    logger.info(f"标准误 (SE): {se:.6f}")
    logger.info(f"95% 置信区间: [{ci[0]:.6f}, {ci[1]:.6f}]")
    
    # 集中式 OLS 验证
    logger.info("\n--- 集中式 OLS 验证 ---")
    X_all = np.vstack(central_X)
    y_all = np.concatenate(central_y)
    X_all_aug = np.column_stack([np.ones((len(y_all), 1)), X_all])
    coef_central, *_ = np.linalg.lstsq(X_all_aug, y_all, rcond=None)
    logger.info(f"集中式 ATE: {coef_central[1]:.6f}")
    logger.info(f"系数误差: {np.abs(ate - coef_central[1]):.2e}")
    
    # 可视化距离保持性 (使用节点 0 的数据)
    logger.info("\n--- 可视化 JL 降维距离保持性 ---")
    df_feat = pd.read_excel(COAT_FEAT_PATH)
    X_full = df_feat.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if X_full.shape[1] == 0:
        X_full = df_feat.apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(dtype=float)
    
    coat_jl = COATWithJL(target_dim=3, random_state=42)
    X_reduced_full = coat_jl.apply_random_projection(X_full)
    coat_jl.visualize_reduction(X_full, X_reduced_full)
    
    return ate, se, ci

if __name__ == "__main__":
    run_experiment()
