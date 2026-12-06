# 基于大语言模型的分布式因果效应估计系统 —— 技术方案文档

> 版本：v1.0  
> 文档类型：系统技术方案（Technical Design & Architecture）  
> 适用场景：以文本/多模态语义特征为协变量的分布式因果效应（ATE/CATE）估计  
> 基线代码资产：CausalCOAT（COAT 隐藏变量发现）+ JL 稀疏随机投影 + 分布式充分统计量回归

---

## 目录

1. [文档概述](#1-文档概述)
2. [需求分析](#2-需求分析)
3. [总体架构设计](#3-总体架构设计)
4. [技术栈选型](#4-技术栈选型)
5. [模块详细设计](#5-模块详细设计)
6. [接口定义规范](#6-接口定义规范)
7. [分布式架构设计](#7-分布式架构设计)
8. [性能指标要求](#8-性能指标要求)
9. [部署运行环境约束](#9-部署运行环境约束)
10. [测试验证标准](#10-测试验证标准)
11. [数据安全与隐私保护机制](#11-数据安全与隐私保护机制)
12. [实施路线图](#12-实施路线图)
13. [风险与对策](#13-风险与对策)
14. [附录](#14-附录)

---

## 1. 文档概述

### 1.1 项目背景与目标

本系统的目标是构建一套**端到端、模块化、可分布式部署**的因果效应估计平台，解决以下核心问题：

1. **协变量高维且非结构化**：因果推断中的协变量 `X` 往往是文本/图像等非结构化数据，无法直接进入因果模型。
2. **LLM 嵌入维度过高**：主流大模型（多模态/文本）输出嵌入通常为 1024～4096 维，直接用于回归会导致：
   - 参数维度爆炸（`p >> n`），估计方差极大；
   - 分布式节点间通信/存储开销高；
   - 共线性与过拟合风险。
3. **数据无法集中**：医疗、金融等场景下数据按机构/节点物理隔离（横向联邦），不能上传原始样本。

系统采用三段式流水线：**LLM 语义编码 → 随机投影降维 → 分布式线性回归求解因果效应**，在保证因果识别有效性的前提下，兼顾精度与通信效率，且不依赖 DML 中复杂的 ML nuisance 模型训练。

### 1.2 系统范围与边界

**范围内（In Scope）**

- LLM/多模态模型的统一特征提取适配（含分布式并行调用与缓存）；
- 多种随机投影算法的可插拔降维；
- HTTP/gRPC/MQTT 多协议分布式求解与调度；
- 标准化 RESTful API（校验、鉴权、限流）；
- 可视化界面（任务配置、监控、结果展示、溯源导出）。

**范围外（Out of Scope）**

- 自研基础大模型训练/微调（仅做推理调用与轻量 LoRA 适配）；
- 因果结构发现算法本身的重新实现（复用 COAT 输出作为先验/特征）；
- 非因果类通用 BI 报表功能。

### 1.3 术语表

| 术语 | 说明 |
|---|---|
| `X` / 协变量 | 参与因果调整的非结构化变量的语义表示原始来源（文本/图像） |
| `X'` / 嵌入向量 | LLM 编码后的数值向量（高维） |
| `X̃` / 降维特征 | 随机投影后的低维数值向量 |
| `T` / 处理变量 | 干预/处理（treatment） |
| `Y` / 结果变量 | 关注的结果（outcome） |
| ATE / CATE | 平均处理效应 / 条件平均处理效应 |
| JL 引理 | Johnson–Lindenstrauss 引理，保证随机投影近似保距 |
| 充分统计量 | `X^T X`、`X^T y` 等聚合量，横向联邦下的最小通信载体 |
| 横向联邦 | 各节点同特征、不同样本 |
| 纵向联邦 | 各节点同样本、不同特征 |
| 节点（Node） | 持有本地数据分片并执行计算的分布式工作单元 |
| 协调器（Coordinator） | 负责任务编排、聚合、结果汇总的中心组件 |

### 1.4 设计原则

1. **模块化与可插拔**：LLM 适配器、投影算法、求解算法、通信协议均通过注册表（Registry）+ 抽象接口实现热插拔。
2. **数据不出域**：原始样本与高维嵌入默认不离开节点，仅向上传递充分统计量或加密中间量。
3. **确定性可复现**：随机投影矩阵由 `(seed, n_features, n_components, method)` 完全决定，通过矩阵哈希校验全局一致。
4. **通信高效**：以统计量聚合替代原始数据传输，通信复杂度从 `O(np)` 降至 `O(p²)`。
5. **可观测与可审计**：全链路 OpenTelemetry 埋点 + 任务 DAG 溯源 + 不可篡改审计日志。
6. **故障可恢复**：任务幂等、断点续跑、检查点（checkpoint）机制。

---

## 2. 需求分析

### 2.1 功能需求追踪矩阵

| 编号 | 需求 | 对应模块 | 关键能力 |
|---|---|---|---|
| FR-1 | 兼容主流开源/闭源 LLM API | LLM 适配模块 | OpenAI/Anthropic/Gemini/vLLM/Ollama/Poe 适配 |
| FR-2 | 分布式并行特征提取 | LLM 适配模块 + 编排 | Ray/K8s 并行、批量提取 |
| FR-3 | 特征格式统一转换 | LLM 适配模块 | 统一 Schema、维度对齐、类型规约 |
| FR-4 | 分布式特征缓存 | 缓存组件 | 内容寻址三级缓存 |
| FR-5 | 容错（超时/重试/降级） | LLM 适配模块 | 退避重试、熔断、备用模型 |
| FR-6 | 负载均衡与配额管控 | LLM 适配模块 + 网关 | Key 池轮询、令牌桶、并发信号量 |
| FR-7 | 多种随机投影可插拔 | 投影模块 | 策略注册表 |
| FR-8 | 降维/矩阵规则/归一化可配置 | 投影模块 + 前端 | 配置化 + 可视化 |
| FR-9 | 分片降维与一致性 | 投影模块 | 行/列分片、哈希校验 |
| FR-10 | 降维性能监控与结果校验 | 投影模块 + 观测 | 指标 + JL 保距检验 |
| FR-11 | 多协议通信 | 求解器 | HTTP/gRPC/MQTT |
| FR-12 | 多种因果估计求解算法 | 求解器 | OLS/岭/IV/DML/GLM/ADMM |
| FR-13 | 横向/纵向联邦 | 求解器 | 统计量聚合 / 安全聚合 |
| FR-14 | 断点续跑/一致性校验/资源动态分配 | 求解器 + 编排 | Checkpoint、校验、自动扩缩 |
| FR-15 | RESTful API（校验/鉴权/限流） | API 网关 | Pydantic/ OAuth2/ 令牌桶 |
| FR-16 | 可视化界面 | 前端 | 配置、监控、展示、导出 |
| FR-17 | 过程数据溯源导出 | 元数据 + 前端 | DAG + 参数 + 产物打包 |

### 2.2 非功能需求

| 类别 | 要求 |
|---|---|
| 性能 | 特征提取吞吐 ≥ 200 samples/s/节点（批处理）；降维 ≥ 10k samples/s/节点；求解 P95 延迟 ≤ 3s（横向 OLS，p≤500） |
| 可用性 | API 服务可用性 ≥ 99.9%；求解任务成功率 ≥ 99% |
| 一致性 | 分布式求解结果与集中式基准相对误差 ≤ 1e-9（精确法）；JL 保距相对失真均值 ≤ 0.15 |
| 可扩展 | 支持 ≥ 100 节点横向联邦；水平扩展线性加速比 ≥ 0.8 |
| 安全 | 全链路 TLS；数据不出域；支持差分隐私与安全聚合 |
| 可维护 | 模块解耦，单模块替换不影响整体；配置热更新 |

---

## 3. 总体架构设计

### 3.1 分层架构

```
┌────────────────────────────────────────────────────────────────────┐
│                        接入层 (Access Layer)                        │
│   Web UI (React)   │  RESTful API Gateway  │  CLI / SDK             │
│   鉴权(OAuth2/JWT) │  参数校验(Pydantic)   │  限流(令牌桶)           │
└───────────────────────────────┬────────────────────────────────────┘
                                │
┌───────────────────────────────▼────────────────────────────────────┐
│                     编排层 (Orchestration Layer)                     │
│   Task Coordinator  │  DAG Scheduler  │  Checkpoint Store            │
│   Ray Head / K8s Job Controller │  资源调度与自动扩缩                 │
└───────────────────────────────┬────────────────────────────────────┘
                                │
┌───────────────────────────────▼────────────────────────────────────┐
│                       计算层 (Compute Layer)                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐   │
│  │ LLM 特征提取  │  │ 随机投影降维  │  │  分布式优化求解器           │   │
│  │ Adapter Pool │  │ Projector    │  │  OLS/Ridge/IV/DML/GLM     │   │
│  │ (Node Worker)│  │ (Node Worker)│  │  (Node Worker + Aggregator)│  │
│  └──────────────┘  └──────────────┘  └──────────────────────────┘   │
│  通信抽象: HTTP / gRPC / MQTT                                        │
└───────────────────────────────┬────────────────────────────────────┘
                                │
┌───────────────────────────────▼────────────────────────────────────┐
│                        存储层 (Storage Layer)                        │
│  PostgreSQL(元数据) │ Redis(缓存/队列) │ MinIO/S3(产物) │ Parquet(特征)│
└───────────────────────────────┬────────────────────────────────────┘
                                │
┌───────────────────────────────▼────────────────────────────────────┐
│                   可观测与治理层 (Observability)                     │
│  Prometheus + Grafana │ OpenTelemetry │ Loki │ 审计日志 + Vault      │
└────────────────────────────────────────────────────────────────────┘
```

### 3.2 逻辑组件图

```mermaid
graph TB
    UI[Web UI / SDK] --> GW[API Gateway]
    GW --> AUTH[Auth & Rate Limit]
    GW --> COORD[Task Coordinator]
    COORD --> SCHED[DAG Scheduler]
    SCHED --> N_LLM[LLM Feature Workers]
    SCHED --> N_PROJ[Projection Workers]
    SCHED --> N_SOLVE[Solver Workers]
    N_LLM --> CACHE[(Multi-tier Cache)]
    N_LLM --> LLM[LLM Providers / Local vLLM]
    N_PROJ --> REG[Projection Strategy Registry]
    N_SOLVE --> ALGO[Solver Algorithm Registry]
    N_SOLVE --> TRANS[Transport Layer HTTP/gRPC/MQTT]
    COORD --> META[(Metadata DB)]
    COORD --> CKPT[(Checkpoint/Queue)]
    N_PROJ --> ART[(Artifact Store S3/MinIO)]
    COORD --> OBS[Observability]
```

### 3.3 部署拓扑（参考）

```mermaid
graph LR
    subgraph K8s_Cluster
        subgraph Control_Plane
            GW[Gateway x2]
            COORD[Coordinator x2 HA]
        end
        subgraph Worker_Pool
            W1[Node Worker 1..N]
            W2[Node Worker ...]
        end
        subgraph Data_Plane
            PG[(PostgreSQL HA)]
            RD[(Redis Cluster)]
            S3[(MinIO/S3)]
        end
    end
    subgraph Edge_Sites
        E1[Hospital A Node]
        E2[Hospital B Node]
    end
    E1 --> GW
    E2 --> GW
    W1 --> RD
    W1 --> S3
```

### 3.4 端到端数据流

```mermaid
sequenceDiagram
    participant U as 用户/前端
    participant G as API Gateway
    participant C as Coordinator
    participant F as LLM Worker
    participant P as Projection Worker
    participant S as Solver Worker
    participant A as Aggregator

    U->>G: POST /api/v1/tasks (配置: 数据源/模型/投影/求解)
    G->>C: 创建任务, 生成 task_id
    C-->>U: 202 Accepted {task_id}
    U->>G: GET /api/v1/tasks/{task_id}/stream (SSE)
    C->>F: 分片并行: 文本 -> X'(嵌入)
    F->>F: 缓存查询/写入
    F-->>C: X' 分片 (或仅本地保留)
    C->>P: 生成投影矩阵(seed) -> X̃ = X'·R
    P-->>C: X̃ 分片 + 矩阵 hash
    C->>S: 计算本地充分统计量 (A_i, b_i, n_i, RSS_i)
    S-->>A: 上报统计量 (HTTP/gRPC/MQTT)
    A->>A: 聚合并求解 beta, 方差, CI
    A-->>C: 全局结果
    C-->>U: 结果推送 + 可导出溯源包
```

---

## 4. 技术栈选型

| 层次 | 选型 | 理由 |
|---|---|---|
| 主研发语言 | Python 3.10+ | 与现有 COAT/JL/回归代码一致，生态丰富 |
| 高性能组件语言 | Go 1.21+（可选） | 网关/高频通信/求解器热路径 |
| Web 框架 | FastAPI + Uvicorn/Gunicorn | 异步、Pydantic 校验、自动 OpenAPI |
| 数据校验 | Pydantic v2 | 强类型、性能好 |
| 分布式计算 | Ray（已有基础）+ Kubernetes | Actor/Task 抽象，支持 autoscaler |
| 任务编排 | Ray Workflow / Prefect | DAG、重试、断点续跑 |
| 通信协议 | HTTP(REST)/gRPC(protobuf)/MQTT | 覆盖同步、高性能、低带宽弱网场景 |
| MQTT Broker | EMQX / Mosquitto | 边缘节点弱网可靠投递 |
| 消息队列/流 | Redis Streams（轻量）/ Kafka（大规模） | 任务队列、checkpoint、事件流 |
| LLM 网关 | LiteLLM（统一路由）+ 自研 Adapter | 兼容 OpenAI/Anthropic/Gemini/vLLM/Ollama |
| LLM 运行时 | vLLM / Ollama（自托管开源） | 私有化部署、合规 |
| 数值计算 | NumPy / SciPy | 投影与回归核心 |
| 统计建模 | statsmodels（基准）/ scikit-learn | 集中式对照、投影算法 |
| 降维 | 自研稀疏投影 + sklearn | 已有 Achlioptas 实现可复用 |
| 因果建模 | 自研 DML/IV + EconML（可选） | 扩展 CATE |
| 元数据库 | PostgreSQL 15 | 事务、JSONB、成熟 |
| 缓存 | Redis 7（集群） | 三级缓存、限流、队列 |
| 对象存储 | MinIO / S3 | 特征、投影矩阵、结果产物 |
| 特征列存 | Parquet (PyArrow) | 高效列存与分片 |
| 前端 | React 18 + TypeScript + Vite | 组件化、生态好 |
| UI 组件 | Ant Design + ECharts/D3 | 表单、图表、森林图 |
| 权限 | Keycloak (OIDC) + JWT + RBAC | 标准、可对接企业 SSO |
| 网关限流 | Redis 令牌桶 / Kong | 分布式限流 |
| 可观测 | Prometheus + Grafana + OpenTelemetry + Loki | 指标/追踪/日志三位一体 |
| 容器编排 | Docker + Kubernetes + Helm | 标准交付 |
| 服务网格 | Istio（mTLS） | 零信任、流量治理 |
| 密钥管理 | HashiCorp Vault | 密钥/凭证集中管理 |
| CI/CD | GitHub Actions / GitLab CI + ArgoCD | 自动化构建与 GitOps 部署 |

---

## 5. 模块详细设计

### 5.1 分布式 LLM 特征提取接口适配模块

#### 5.1.1 目标

兼容主流开源/闭源 LLM API，支持分布式节点并行调用，实现批量特征提取、格式统一与分布式缓存，并具备超时重试、负载均衡、配额管控的容错能力。

#### 5.1.2 分层结构

```
llm_adapters/
├── base.py               # LLMAdapter 抽象基类
├── adapters/
│   ├── openai_adapter.py     # OpenAI / Azure OpenAI（兼容现有 openai_utils.LLM_openai）
│   ├── anthropic_adapter.py  # Claude
│   ├── gemini_adapter.py     # Google Gemini
│   ├── vllm_adapter.py       # 自托管 vLLM（OpenAI 兼容协议）
│   ├── ollama_adapter.py     # 本地 Ollama
│   └── poe_adapter.py        # Poe（兼容 README 中 chat bot 调用）
├── router.py             # LiteLLM 统一路由 + 模型回退
├── pool.py               # Key 池 / 并发信号量 / 令牌桶配额
├── cache.py              # 三级缓存
├── schema.py             # 统一特征 Schema 与校验
└── extractor.py          # 分布式批量提取主逻辑
```

#### 5.1.3 抽象接口

```python
class LLMAdapter(ABC):
    @abstractmethod
    def embed(self, texts: list[str], *, model: str, **cfg) -> "FeatureBatch": ...
    @abstractmethod
    async def aembed(self, texts: list[str], *, model: str, **cfg) -> "FeatureBatch": ...
    @abstractmethod
    def health(self) -> "HealthStatus": ...
```

支持两种**提取策略**：

| 策略 | 说明 | 适用 |
|---|---|---|
| `native_embedding` | 直接调用嵌入端点返回向量 | 有 embedding 接口的模型 |
| `structured_structured` | 提示 LLM 输出结构化 JSON 评分 → 数值化 | 无嵌入接口但可对话 |
| `cot_extraction` | CoT 推理后抽取语义维度 | 需可解释语义维度（对齐 COAT） |

#### 5.1.4 分布式并行

- **调度单位**：每个节点为一个 Ray Actor（或 K8s Job Pod），持有本地文本分片。
- **批处理**：`batch_size` 可配（默认 32），按 token 预算动态切分，避免超长请求。
- **并发控制**：`asyncio.Semaphore(max_concurrency)` + Key 池轮询实现负载均衡。
- **结果归集**：节点默认在本地保留 `X'`，仅回传元数据（行数、维度、校验和）；如需汇聚，走加密通道或安全聚合。

#### 5.1.5 分布式缓存（三级）

| 层级 | 介质 | 命中延迟 | 说明 |
|---|---|---|---|
| L1 | 进程内 LRU | <1ms | 热点样本 |
| L2 | Redis 集群 | ~1ms | 跨节点共享 |
| L3 | 对象存储 | ~10ms | 冷数据、持久化 |

- **缓存键**：`sha256(normalized_prompt + model + strategy + params_version)`，实现内容寻址、跨节点去重。
- **失效**：随 `params_version` 与模型版本变更自动失效。

#### 5.1.6 容错机制

| 机制 | 实现 |
|---|---|
| 超时 | `timeout` 可配（默认 30s），超时计入重试 |
| 重试 | 指数退避 + 抖动（`base=0.5s, factor=2, max=5`），仅对可重试错误（429/5xx） |
| 熔断 | 滑窗失败率 > 50% 触发熔断，半开探测恢复 |
| 降级 | 主模型不可用时回退到备用模型（`fallback_chain`） |
| 幂等 | 请求携带 `idempotency_key`，重复调用命中缓存 |

#### 5.1.7 统一特征格式（Schema）

```json
{
  "sample_id": "ag7_000123",
  "vector": [0.12, -0.03, "..."],
  "dim": 1536,
  "model": "gpt-4o-mini",
  "strategy": "native_embedding",
  "normalized": false,
  "checksum": "sha256:...",
  "provenance": {"node_id": "A", "ts": "2026-01-01T00:00:00Z"}
}
```

#### 5.1.8 参数配置（摘录）

```yaml
extraction:
  model: gpt-4o-mini
  fallback_chain: [claude-3-5-sonnet, vllm-llama3-70b]
  strategy: native_embedding
  feature_dim: 1536
  normalize: l2
  batch_size: 32
  max_concurrency: 16
  timeout_s: 30
  max_retries: 5
  quota:
    qps: 50
    daily_tokens: 20000000
```

---

### 5.2 可配置的随机投影降维模块

#### 5.2.1 目标

实现多种随机投影算法的可插拔接入，支持降维维度、投影矩阵生成规则、归一化策略的可视化配置，兼容分布式分片降维，保证统计一致性与因果识别有效性，并提供性能监控与结果校验。

#### 5.2.2 策略注册表（Plugin）

```python
class ProjectionStrategy(ABC):
    name: str
    @abstractmethod
    def build_matrix(self, n_features: int, n_components: int, *, seed: int):
        """返回 (P, meta)；P 需为确定性生成"""
    @abstractmethod
    def matrix_hash(self, P) -> str: ...
```

内置策略：

| 策略 | 稀疏度 | 依据 | 备注 |
|---|---|---|---|
| `gaussian` | 稠密 | 经典 JL | 精度基准 |
| `achlioptas_sparse` | 2/3 为零 | Achlioptas 2003 | **已有实现可复用** |
| `very_sparse` | 1−1/√k 为零 | Li et al. 2006 | 更省内存 |
| `custom` | 自定义 | 用户上传种子规则 | 实验对比 |

现有 `SparseRandomProjection`（[random_projection.py](file:///d:/CausalCOAT-main/random_projection.py)）与 `DistributedJLController`（[distributed_jl.py](file:///d:/CausalCOAT-main/distributed_jl.py)）可直接作为 `achlioptas_sparse` 策略的参考实现。

#### 5.2.3 矩阵确定性与一致性

- 矩阵由 `(seed, n_features, n_components, method, version)` 唯一确定。
- **一致性校验**：各节点本地生成后计算 `matrix_hash`（SHA-256 覆盖 `indices/indptr/data/shape/dtype`），中心端比对，杜绝"伪一致"。
- **矩阵分发策略**：
  - 轻量：仅广播配置串（seed+形状），各节点本地生成（默认）；
  - 兜底：广播 `.npz` 矩阵 + `.meta`，用于异构实现对齐。

#### 5.2.4 分布式分片降维

| 分片方式 | 做法 | 一致性保障 |
|---|---|---|
| 行分片（样本维，横向） | 各节点独立执行 `X'_i · P`，P 全局一致 | 结果等价于集中式（逐元素一致） |
| 列分片（特征维，纵向） | 需 AllReduce 拼接或按列块投影后求和 | 需通信协调，投影可分解为 `Σ_j X'_j P_j` |

#### 5.2.5 归一化策略

| 策略 | 需要全局统计量 | 分布式实现 |
|---|---|---|
| `none` | 否 | 直接投影 |
| `l2` | 否 | 逐样本归一化 |
| `standardize` | 均值/方差 | 两遍法或 Welford 增量聚合 |
| `minmax` | 全局 min/max | 一次聚合 |

#### 5.2.6 因果识别有效性保障

1. **保距性**：投影近似保持样本间欧氏距离，JL 引理保证 `(1±ε)` 内保距，`k = O(ε⁻² log n)`。
2. **线性结构保持**：`X' → X̃ = X'·R` 为线性映射，回归系数在投影空间中重参数化，不破坏 `T-Y` 线性可加关系。
3. **混杂控制有效性**：投影不引入与 `T`、`Y` 相关的系统性偏置（随机矩阵独立于数据）。
4. **验证指标**：投影前后相关系数、条件独立检验、与集中式 ATE 对比偏差。

#### 5.2.7 性能监控与结果校验

**监控指标**：投影耗时、吞吐、矩阵 `nnz` 与稀疏度、峰值内存、压缩率、保距失真分布。

**校验手段**：
- JL 保距检验：随机抽样成对距离，统计相对失真 `|d'−d|/d`；
- 与集中式对照：一致性误差 `‖X̃_dist − X̃_central‖`；
- 矩阵哈希比对。

现有 `COATWithJL.visualize_reduction`（[coat_with_jl.py](file:///d:/CausalCOAT-main/coat_with_jl.py)）已实现保距可视化，可作为该模块校验子功能的基础。

---

### 5.3 支持多种通信协议的分布式优化求解器

#### 5.3.1 目标

覆盖 HTTP/gRPC/MQTT 等主流协议，实现节点间高效同步与任务调度，内置多种因果估计求解算法，支持横向/纵向联邦并行计算，具备断点续跑、一致性校验、资源动态分配能力。

#### 5.3.2 通信抽象层

```python
class Transport(ABC):
    @abstractmethod
    def send(self, endpoint: str, payload: bytes) -> bytes: ...
    @abstractmethod
    def broadcast(self, payload: bytes) -> list[bytes]: ...
```

| 协议 | 实现 | 适用场景 | 特性 |
|---|---|---|---|
| HTTP/REST | FastAPI + httpx | 跨域、易调试、默认 | 简单、无状态 |
| gRPC | grpcio + protobuf | 高频、低延迟、强类型 | 双向流、压缩 |
| MQTT | paho-mqtt + EMQX | 边缘/弱网、低带宽 | 发布订阅、QoS、断线重连 |

选型策略：由 `transport` 配置项决定；弱网边缘默认 MQTT，数据中心内默认 gRPC，跨组织默认 HTTP。

#### 5.3.3 求解算法注册表

| 算法 | 通信轮数 | 载体 | 场景 |
|---|---|---|---|
| 分布式 OLS | 1 | `(A_i, b_i, n_i)` | 横向、线性（**已有实现**） |
| 分布式 Ridge | 1 | `(A_i, b_i, n_i)` + λ | 共线性/高维 |
| 分布式 2SLS/IV | 2 | 一阶段 + 二阶段统计量 | 内生性 |
| 分布式 DML | 2×K（K 折） | nuisance 预测 + 残差统计量 | 非线性混杂 |
| 分布式 GLM (IRLS) | 多轮 | 梯度/权重矩阵 | 非高斯结果 |
| ADMM | 多轮 | 原始/对偶变量 | 一般凸问题、纵向 |

现有 `DistributedLinearRegression`（[distributed_linear_regression.py](file:///d:/CausalCOAT-main/distributed_linear_regression.py)）已实现分布式 OLS 与方差/置信区间，是本模块的基线算法。

#### 5.3.4 横向联邦（同特征、不同样本）

1. 各节点本地计算 `A_i = X_i^T X_i`、`b_i = X_i^T y_i`、`n_i`、`RSS_i`；
2. 聚合：`A = ΣA_i`，`b = Σb_i`；
3. 求解：`β̂ = A⁻¹b`（奇异时用 `lstsq`）；
4. 方差：`σ² = RSS/(n−p)`，`Cov(β̂) = σ² A⁻¹`，输出标准误与置信区间。

> 通信量：`O(p² + p)`，与样本量无关，是本方案效率优势的核心。

#### 5.3.5 纵向联邦（同样本、不同特征）

1. 样本对齐：PSI（Private Set Intersection）确定公共样本 ID；
2. 各节点持有特征列块，需聚合跨特征交叉项 `X^T X`；
3. 安全聚合：对局部统计量加同态加密/掩码（Secure Aggregation），中心端仅得聚合结果；
4. 交替/ADMM 更新协调跨节点参数。

#### 5.3.6 断点续跑与一致性校验

- **Checkpoint**：每完成一个子任务（分片提取 / 投影 / 统计量上报）落盘到 Redis/Postgres，记录 `task_id + stage + shard_id + checksum`；
- **幂等**：子任务以 `(task_id, stage, shard_id)` 为键，重复执行直接跳过；
- **续跑**：协调器重启后从 checkpoint 恢复 DAG，仅重跑未完成分支；
- **一致性校验**：聚合结果校验和（Σ 校验和比对）、与集中式基准的二范数误差、跨副本结果比对。

#### 5.3.7 资源动态分配

- K8s HPA：按 CPU/GPU 利用率与队列深度扩缩 Pod；
- Ray autoscaler：按待处理 Task 数量扩缩 Worker；
- 优先级队列：多任务按 `priority` + `deadline` 调度，支持抢占与配额隔离。

---

### 5.4 支撑组件

#### 5.4.1 API 网关（含防护）

- **参数校验**：Pydantic v2 模型 + JSON Schema，非法请求返回 `422`；
- **权限控制**：OIDC（Keycloak）签发 JWT，RBAC 角色（admin/researcher/viewer），资源级鉴权；
- **限流**：Redis 令牌桶（全局 + 用户 + IP 三维度），超限返回 `429` + `Retry-After`；
- **幂等**：`Idempotency-Key` 头，重复创建任务返回同一 `task_id`；
- **审计**：所有写操作记录操作人、时间、参数摘要。

#### 5.4.2 可视化界面

| 功能 | 说明 |
|---|---|
| 任务配置管理 | 向导式配置数据源、模型、投影算法与维度、求解算法、隐私参数 |
| 运行状态监控 | WebSocket/SSE 实时日志、阶段进度条、节点健康、资源曲线 |
| 结果展示 | ATE/CATE 点估计 + 置信区间森林图、系数表、保距散点、混淆诊断图 |
| 溯源导出 | 一键导出任务 DAG + 全参数 + 数据版本 + 投影矩阵哈希 + 结果（ZIP/PDF） |

#### 5.4.3 元数据与溯源

- 记录 `dataset_version`、`model_version`、`params`、`matrix_hash`、`code_commit`；
- 溯源包结构：`manifest.json` + `params.yaml` + `metrics.json` + 产物校验和，支持"同配置必得同结果"复现。

---

## 6. 接口定义规范

### 6.1 RESTful API 规范

**通用约定**

| 项 | 规范 |
|---|---|
| Base URL | `/api/v1` |
| 认证 | `Authorization: Bearer <JWT>` |
| 内容类型 | `application/json; charset=utf-8` |
| 幂等 | 写操作支持 `Idempotency-Key` |
| 分页 | `?page=1&page_size=20`，响应含 `total` |
| 追踪 | `X-Request-Id` 全链路透传 |
| 时间 | ISO-8601 UTC |

**核心端点**

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/auth/token` | 获取访问令牌 |
| POST | `/datasets` | 注册数据集（含版本、分片信息） |
| GET | `/datasets/{id}` | 查询数据集元数据 |
| POST | `/tasks` | 创建因果估计任务 |
| GET | `/tasks/{id}` | 查询任务状态与摘要 |
| GET | `/tasks/{id}/stream` | SSE 实时状态流 |
| POST | `/tasks/{id}/cancel` | 取消任务 |
| POST | `/tasks/{id}/resume` | 断点续跑 |
| GET | `/tasks/{id}/results` | 获取结果（ATE/CI/系数/诊断） |
| GET | `/tasks/{id}/provenance` | 获取溯源包 |
| GET | `/projection/strategies` | 列出可用投影策略 |
| POST | `/projection/validate` | 投影一致性/保距校验 |
| GET | `/healthz` `/readyz` `/metrics` | 健康与指标 |

**创建任务请求示例**

```http
POST /api/v1/tasks
Authorization: Bearer <JWT>
Idempotency-Key: 8f2c...
Content-Type: application/json
```

```json
{
  "name": "ag7-llm-causal-001",
  "dataset": {"id": "ag7_v20240513", "version": "1.0", "shards": 4},
  "extraction": {
    "adapter": "openai",
    "model": "gpt-4o-mini",
    "strategy": "native_embedding",
    "feature_dim": 1536,
    "normalize": "l2"
  },
  "projection": {
    "strategy": "achlioptas_sparse",
    "n_components": 300,
    "seed": 42
  },
  "solver": {
    "algorithm": "distributed_ols",
    "federation": "horizontal",
    "transport": "grpc",
    "fit_intercept": true,
    "treatment": "recmd",
    "outcome": "score"
  },
  "privacy": {"dp_epsilon": null, "secure_aggregation": true},
  "priority": "normal"
}
```

**统一响应包**

```json
{
  "code": 0,
  "message": "ok",
  "request_id": "...",
  "data": { }
}
```

**错误码**

| HTTP | code | 含义 |
|---|---|---|
| 400 | 40001 | 参数非法 |
| 401 | 40100 | 未认证 |
| 403 | 40300 | 无权限 |
| 404 | 40400 | 资源不存在 |
| 409 | 40900 | 状态冲突 |
| 422 | 42200 | 校验失败（含字段明细） |
| 429 | 42900 | 触发限流 |
| 500 | 50000 | 服务内部错误 |
| 503 | 50300 | 依赖不可用/熔断 |

### 6.2 gRPC 接口（内部）

```proto
service SolverService {
  rpc SubmitLocalStatistics (StatsRequest) returns (AckResponse);
  rpc FetchGlobalModel     (ModelQuery)   returns (ModelResponse);
  rpc StreamTaskStatus     (TaskQuery)    returns (stream StatusEvent);
}
```

### 6.3 MQTT 主题设计

| 主题 | 方向 | QoS | 载荷 |
|---|---|---|---|
| `causal/tasks/{task_id}/dispatch` | 中心→节点 | 1 | 任务分派 |
| `causal/nodes/{node_id}/stats` | 节点→中心 | 1 | 充分统计量 |
| `causal/tasks/{task_id}/status` | 节点→中心 | 0 | 心跳/进度 |
| `causal/tasks/{task_id}/result` | 中心→订阅方 | 1 | 最终结果 |

---

## 7. 分布式架构设计

### 7.1 节点角色

| 角色 | 职责 | 部署 |
|---|---|---|
| Gateway | 接入、鉴权、限流、路由 | 无状态多副本 |
| Coordinator | 任务编排、DAG、聚合、结果汇总 | 双活 HA |
| Feature Worker | LLM 批量提取（可含 GPU） | 弹性伸缩 |
| Projection Worker | 矩阵生成/降维/校验 | 弹性伸缩 |
| Solver Worker | 本地统计量计算 | 弹性伸缩 |
| Aggregator | 统计量聚合、全局求解 | 单活/主备 |
| Edge Node | 数据持有方，本地计算 | 机构内部署 |

### 7.2 任务 DAG

```mermaid
graph LR
    A[Ingest & Shard] --> B[LLM Extract x N]
    B --> C[Cache Write]
    C --> D[Projection Matrix Build]
    D --> E[Local Project x N]
    E --> F[Local Statistics x N]
    F --> G[Aggregate]
    G --> H[Global Solve]
    H --> I[Variance & CI]
    I --> J[Diagnostics & Visualize]
    J --> K[Provenance Export]
```

每个节点均可作为 Checkpoint 边界，支持从中断处续跑。

### 7.3 一致性协议

- **强一致**：聚合阶段采用单写者（Aggregator 主备 + 分布式锁），保证 `A`、`b` 累加的正确性；
- **最终一致**：缓存与只读副本允许最终一致，通过版本号 `params_version` 收敛；
- **校验**：聚合前后校验和比对，节点上报含 `checksum`；不一致触发重算。

### 7.4 容错与恢复

| 故障 | 处理 |
|---|---|
| 节点宕机 | 任务重新分派到健康节点（幂等重试） |
| 网络抖动 | MQTT QoS1 重投；gRPC 重连退避 |
| 中心宕机 | Coordinator 主备切换，从 checkpoint 恢复 |
| 结果不一致 | 校验和比对失败 → 标记脏分片 → 重算 |
| LLM 限流 | 退避重试 + 模型降级 + 配额排队 |

### 7.5 资源动态分配

- 指标驱动扩缩：队列深度、CPU/GPU 利用率、P95 延迟；
- 混合调度：在线任务（低延迟）与批任务（高吞吐）分池；
- 配额与隔离：按租户/项目设置 CPU/内存/Token 配额。

---

## 8. 性能指标要求

### 8.1 SLI / SLO

| 指标 | 目标（SLO） |
|---|---|
| API 可用性 | ≥ 99.9%（月） |
| API 写操作 P95 延迟 | ≤ 300ms |
| API 读操作 P95 延迟 | ≤ 150ms |
| 任务创建→首字节结果 | ≤ 5s（小规模） |
| 特征提取吞吐 | ≥ 200 samples/s/节点 |
| 降维吞吐 | ≥ 10k samples/s/节点 |
| 求解 P95 延迟（p≤500） | ≤ 3s |
| 求解任务成功率 | ≥ 99% |
| 一致性相对误差 | ≤ 1e-9（精确法） |
| JL 保距失真均值 | ≤ 0.15 |

### 8.2 容量规划（参考）

| 规模 | 样本量 | 节点数 | 并行度 | 备注 |
|---|---|---|---|---|
| 小 | 1e3 | 1 | 1 | 开发验证 |
| 中 | 1e5 | 4–8 | 8 | 单机构横向 |
| 大 | 1e7 | 16–100 | 64 | 多机构横向联邦 |

### 8.3 压测目标

- Locust/k6 模拟并发：100 QPS 持续 30 min，错误率 < 0.1%；
- 求解器：100 节点并发上报统计量，聚合正确率 100%，聚合延迟 P95 ≤ 1s。

---

## 9. 部署运行环境约束

### 9.1 硬件

| 组件 | 最低 | 推荐 |
|---|---|---|
| Gateway/Coordinator | 4 vCPU / 8 GB | 8 vCPU / 16 GB |
| Feature Worker | 8 vCPU / 16 GB | 16 vCPU / 32 GB（GPU 可选） |
| Projection/Solver Worker | 4 vCPU / 8 GB | 8 vCPU / 16 GB |
| PostgreSQL | 4 vCPU / 16 GB / SSD | 8 vCPU / 32 GB 主备 |
| Redis | 2 vCPU / 4 GB | 4 vCPU / 8 GB 集群 |
| MinIO/S3 | 按数据量 | 多副本纠删码 |
| GPU（自托管 LLM） | 无 | A100/H100 或 24G+ 显存卡 |

### 9.2 软件环境

- OS：Linux（Ubuntu 22.04 LTS / CentOS Stream 9）
- 容器：Docker 24+，Kubernetes 1.28+
- Python：3.10–3.12（虚拟环境/镜像隔离）
- 关键依赖：`numpy scipy scikit-learn pandas pyarrow fastapi pydantic ray grpcio paho-mqtt redis psycopg minio openai litellm openpyxl`（现有代码已使用 `pandas/numpy/scipy/sklearn/openai/openpyxl`）
- Broker：EMQX / Kafka（按规模选择）

### 9.3 配置管理

- ConfigMap/Secret 管理配置与凭证；Vault 注入密钥；
- 配置分层：全局默认 → 租户覆盖 → 任务覆盖；
- 支持配置热更新（不影响运行中任务）。

### 9.4 网络约束

- 节点间默认内网；跨机构走 TLS 隧道/VPN；
- 弱网边缘（<1 Mbps）自动降级为 MQTT + 减小批次、开启压缩。

---

## 10. 测试验证标准

### 10.1 测试分层

| 层级 | 工具 | 覆盖 |
|---|---|---|
| 单元测试 | pytest + coverage（目标 ≥ 80%） | 适配器、投影、统计量、求解 |
| 集成测试 | pytest + testcontainers | 缓存、DB、消息队列联动 |
| 端到端 | 场景脚本 | AppleGastronome / Neuropathic benchmark 全流程 |
| 性能测试 | Locust / k6 / 自研压测 | API 与求解吞吐 |
| 混沌测试 | Litmus / Chaos Mesh | 节点宕机、网络分区、限流 |
| 一致性测试 | 对比集中式 OLS | 相对误差阈值 |
| 因果有效性测试 | 基准数据集 | ATE 偏差、置信区间覆盖率 |

### 10.2 验收标准

1. **功能**：3 大模块 + 支撑组件全部用例通过；
2. **数值**：分布式结果与集中式基准相对误差 `≤ 1e-9`（OLS）；ATE 估计在基准数据集上偏差 `≤ 5%`；
3. **降维**：JL 保距失真均值 `≤ 0.15`，投影矩阵跨节点哈希完全一致；
4. **性能**：达到 8.1 节 SLO；
5. **容错**：断点续跑成功率 100%，节点宕机自动重派；
6. **安全**：渗透测试无高危漏洞；审计日志完整。

### 10.3 基准数据集

- **AppleGastronome**（现有）：`recmd`/`score` 为 T/Y，COAT 提取语义特征；
- **Neuropathic**（现有）：症状→诊断文本，验证医疗场景；
- 合成数据：已知真实 ATE，验证估计无偏性。

---

## 11. 数据安全与隐私保护机制

### 11.1 传输与存储安全

- 全链路 TLS 1.3；服务网格 mTLS（Istio）实现零信任；
- 存储加密：Postgres TDE、对象存储 SSE、字段级加密（PII）；
- 密钥集中管理（Vault），支持自动轮换。

### 11.2 访问控制

- OIDC 单点登录 + JWT；
- RBAC：`admin` / `researcher` / `viewer` / `auditor`，资源级授权；
- 最小权限原则；服务账号短期凭证。

### 11.3 隐私增强技术

| 技术 | 作用 | 适用 |
|---|---|---|
| 数据不出域 | 原始样本/嵌入不上传 | 全部 |
| 安全聚合 | 统计量加掩码/同态加密后聚合 | 纵向联邦 |
| 差分隐私（DP） | 聚合结果加噪（ε 可配） | 敏感统计发布 |
| 样本对齐 PSI | 纵向联邦样本 ID 求交不泄露 | 纵向联邦 |
| 联邦学习 | 梯度/统计量替代原始数据 | 横向联邦 |

### 11.4 合规与审计

- 符合 GDPR / 个人信息保护法（PIPL）/ HIPAA（医疗场景）要求；
- 数据脱敏与去标识化；数据保留与销毁策略；
- 不可篡改审计日志（操作人、时间、参数、结果哈希），支持合规导出。

---

## 12. 实施路线图

| 阶段 | 目标 | 交付物 |
|---|---|---|
| M0（现状） | COAT + JL + 分布式 OLS 打通 | 现有模块（已完成） |
| M1 | LLM 适配层 + 三级缓存 + 容错 | `llm_adapters/` 模块与单测 |
| M2 | 投影策略注册表 + 分片降维 + 校验 | `projection/` 模块与校验工具 |
| M3 | 通信抽象层（HTTP/gRPC/MQTT）+ 求解注册表 | `transport/`、`solvers/` |
| M4 | API 网关（鉴权/限流/校验）+ 元数据 | FastAPI 服务 + OpenAPI |
| M5 | 可视化界面 + 溯源导出 | React 前端 + 导出包 |
| M6 | 断点续跑 + 资源动态分配 + 安全聚合 | 编排增强 + 隐私模块 |
| M7 | 压测 / 混沌 / 合规测试与上线 | 测试报告 + 部署清单 |

---

## 13. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| LLM 接口不稳定/限流 | 提取失败 | 重试+熔断+多模型降级+自托管备选 |
| 投影质量不足导致因果偏差 | 估计有偏 | 保距检验 + 维度自适应 + 与集中式对照 |
| 分布式不一致 | 结果错误 | 矩阵哈希 + 校验和 + 强一致聚合 |
| 纵向联邦通信复杂 | 性能差 | 安全聚合 + 稀疏投影降通信量 |
| 隐私攻击（重识别） | 合规风险 | DP + 安全聚合 + 最小化上传 |
| 成本（Token 费用） | 预算超支 | 缓存去重 + 配额管控 + 小模型优先 |
| 高维回归共线性 | 估计不稳 | Ridge 正则 + 维度控制 + 诊断 |

---

## 14. 附录

### 14.1 现有代码资产映射

| 现有文件 | 在本系统中的角色 |
|---|---|
| [openai_utils.py](file:///d:/CausalCOAT-main/openai_utils.py) | LLM 适配器参考实现（`LLM_openai`） |
| [random_projection.py](file:///d:/CausalCOAT-main/random_projection.py) | `achlioptas_sparse` 投影策略核心 |
| [distributed_jl.py](file:///d:/CausalCOAT-main/distributed_jl.py) | 投影矩阵一致性控制与哈希校验 |
| [distributed_linear_regression.py](file:///d:/CausalCOAT-main/distributed_linear_regression.py) | `distributed_ols` 求解器与方差估计 |
| [coat_with_jl.py](file:///d:/CausalCOAT-main/coat_with_jl.py) | 端到端流水线与保距可视化基线 |
| [run_full_distributed_pipeline.py](file:///d:/CausalCOAT-main/run_full_distributed_pipeline.py) | 分布式全流程编排原型 |

### 14.2 关键公式

**分布式 OLS**
```
A = Σ_i X_i^T X_i ,  b = Σ_i X_i^T y_i ,  β̂ = A⁻¹ b
σ̂² = RSS / (n − p) ,  Cov(β̂) = σ̂² A⁻¹
ATE = β̂_treatment
```

**JL 引理（保距）**
```
(1−ε)‖u−v‖² ≤ ‖Ru−Rv‖² ≤ (1+ε)‖u−v‖² ,  k = O(ε⁻² ln n)
```

**Achlioptas 稀疏投影**
```
r_ij = √3 · { +1 (概率 1/6) , 0 (概率 2/3) , −1 (概率 1/6) }
```

### 14.3 配置模板（全量摘录）

```yaml
system:
  transport: grpc          # http | grpc | mqtt
  federation: horizontal   # horizontal | vertical
  max_nodes: 100
extraction:
  adapter: openai
  model: gpt-4o-mini
  strategy: native_embedding
  feature_dim: 1536
  normalize: l2
  batch_size: 32
  max_concurrency: 16
  timeout_s: 30
  max_retries: 5
  cache: {l1: true, l2: true, l3: true}
projection:
  strategy: achlioptas_sparse
  n_components: 300
  seed: 42
  normalize: none
  verify: {hash: true, distortion: true}
solver:
  algorithm: distributed_ols
  fit_intercept: true
  treatment: recmd
  outcome: score
  variance: true
privacy:
  secure_aggregation: true
  dp_epsilon: null
observability:
  metrics: prometheus
  tracing: otel
  logs: loki
```

---

**文档结束**
