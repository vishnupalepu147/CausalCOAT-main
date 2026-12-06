"""
分布式 LLM 因果效应估计原型系统 —— RESTful API

启动：
    python -m uvicorn app:app --host 127.0.0.1 --port 8000
接口：
    GET  /                 可视化结果界面
    GET  /api/health       健康检查
    GET  /api/datasets     可用数据集与列信息
    POST /api/runs         运行一次分布式因果效应估计
    GET  /api/runs         历史运行列表
    GET  /api/runs/{id}    单次运行结果
"""
from __future__ import annotations

import datetime
import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import engine

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

app = FastAPI(
    title="分布式 LLM 因果效应估计原型系统",
    description="LLM 特征 -> 随机投影降维 -> 分布式优化求解器(充分统计量聚合 OLS) -> 因果效应可视化",
    version="0.1.0",
)

# 内存中的运行记录（原型级别，重启即清空）
RUNS: Dict[str, Dict[str, Any]] = {}


class RunConfig(BaseModel):
    dataset: str = Field("applegastronome", description="数据集 ID")
    treatment: Optional[str] = Field(None, description="处理变量列名，留空用默认")
    outcome: Optional[str] = Field(None, description="结果变量列名，留空用默认")
    feature_source: str = Field("coat", description="特征来源: coat(LLM 特征) 或 raw(原始数值列)")
    num_nodes: int = Field(4, ge=1, le=64, description="参与方(节点)数量")
    target_dim: int = Field(3, ge=1, le=512, description="随机投影目标维度")
    seed: int = Field(42, description="随机种子（各节点一致以保证投影矩阵同步）")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "time": datetime.datetime.now().isoformat(timespec="seconds")}


@app.get("/api/datasets")
def datasets() -> Dict[str, Any]:
    return {"datasets": engine.list_datasets()}


@app.post("/api/runs")
def create_run(cfg: RunConfig) -> Dict[str, Any]:
    try:
        result = engine.run_pipeline(cfg.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # pragma: no cover - 运行时异常兜底
        raise HTTPException(status_code=500, detail=f"流程执行失败: {exc}")

    result["status"] = "completed"
    result["created_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    RUNS[result["run_id"]] = result
    return result


@app.get("/api/runs")
def list_runs() -> Dict[str, Any]:
    items: List[Dict[str, Any]] = [
        {
            "run_id": r["run_id"],
            "created_at": r.get("created_at"),
            "config": r["config"],
            "ate": r["summary"]["ate"],
        }
        for r in sorted(RUNS.values(), key=lambda x: x.get("created_at", ""), reverse=True)
    ]
    return {"runs": items}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> Dict[str, Any]:
    if run_id not in RUNS:
        raise HTTPException(status_code=404, detail="运行记录不存在")
    return RUNS[run_id]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
