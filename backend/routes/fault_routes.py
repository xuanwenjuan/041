from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from typing import Dict, Any

from ..schemas import (
    FaultInjectRequest, FaultRestoreRequest,
    FaultInjectResponse, FaultStatusResponse
)
from ..services import TrainingService, FaultReportGenerator
from ..environment import FaultInjectionEnv, MicrogridEnv

router = APIRouter(prefix="/fault", tags=["N-1 Fault Injection"])

fault_env: FaultInjectionEnv = None
training_service = TrainingService()
report_generator = FaultReportGenerator()


def _ensure_env() -> FaultInjectionEnv:
    global fault_env
    if fault_env is None:
        if not training_service.mappo:
            training_service.initialize(use_storage=False)
        fault_env = FaultInjectionEnv(max_steps=24)
    return fault_env


@router.post("/inject", response_model=FaultInjectResponse)
async def inject_fault(request: FaultInjectRequest):
    env = _ensure_env()
    result = env.inject_fault(request.line_id)
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("message", "Unknown line"))
    return result


@router.post("/restore")
async def restore_fault(request: FaultRestoreRequest):
    env = _ensure_env()
    result = env.restore_fault(request.line_id)
    return result


@router.get("/status", response_model=FaultStatusResponse)
async def get_fault_status():
    env = _ensure_env()
    status = env.get_fault_status()
    return status


@router.post("/reset")
async def reset_fault_env():
    global fault_env
    fault_env = FaultInjectionEnv(max_steps=24)
    if training_service.mappo:
        obs, info = fault_env.reset()
    return {"status": "reset", "disconnected_lines": []}


@router.post("/simulate-with-fault")
async def simulate_with_fault(line_id: str, pre_fault_steps: int = 12, post_fault_steps: int = 24):
    env = _ensure_env()
    if not training_service.mappo:
        training_service.initialize(use_storage=False)

    obs, info = env.reset(seed=42)
    env.disconnected_lines = set()

    pre_history = []
    for _ in range(pre_fault_steps):
        actions, _, _ = training_service.mappo.select_actions(obs, deterministic=True)
        obs, rewards, terminated, truncated, info = env.step(actions)
        info["rewards"] = rewards
        info["phase"] = "pre-fault"
        pre_history.append(info)
        if terminated or truncated:
            break

    fault_result = env.inject_fault(line_id)

    post_history = []
    for _ in range(post_fault_steps):
        actions, _, _ = training_service.mappo.select_actions(obs, deterministic=True)
        obs, rewards, terminated, truncated, info = env.step(actions)
        info["rewards"] = rewards
        info["phase"] = "post-fault"
        post_history.append(info)
        if terminated or truncated:
            break

    env.restore_fault(line_id)

    return {
        "fault_result": fault_result,
        "pre_fault_steps": pre_history,
        "post_fault_steps": post_history,
        "total_steps": len(pre_history) + len(post_history)
    }


@router.get("/report")
async def generate_fault_report(line_id: str):
    env = _ensure_env()
    if not training_service.mappo:
        training_service.initialize(use_storage=False)

    fault_env = FaultInjectionEnv(max_steps=24)
    obs, info = fault_env.reset(seed=42)

    fault_result = fault_env.inject_fault(line_id)

    pdf_bytes = report_generator.generate_report(fault_env, training_service.mappo, line_id, fault_result)

    fault_env.restore_fault(line_id)

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=fault_report_{line_id}.pdf"}
    )


import io
