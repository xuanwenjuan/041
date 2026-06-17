from fastapi import APIRouter, Request, HTTPException
from typing import Dict, List, Any

from ..schemas import (
    AgentLockRequest, AgentActionRequest, AgentStatusResponse,
    CoordinatorStatusResponse, SemiAutoSimulationRequest,
    SemiAutoSimulationResponse
)
from ..services import HumanMachineCoordinator
from ..environment import MicrogridEnv

router = APIRouter(prefix="/coordinator", tags=["Human-Machine Coordinator"])


def get_coordinator(request: Request) -> HumanMachineCoordinator:
    if not hasattr(request.app.state, "coordinator"):
        request.app.state.coordinator = HumanMachineCoordinator()
    return request.app.state.coordinator


@router.get("/status", response_model=CoordinatorStatusResponse)
async def get_coordinator_status(request: Request):
    coordinator = get_coordinator(request)
    return coordinator.get_status()


@router.post("/lock", response_model=AgentStatusResponse)
async def lock_agent(request: Request, body: AgentLockRequest):
    coordinator = get_coordinator(request)
    result = coordinator.lock_agent(body.agent_name, body.manual_action)
    if not result.get("success", False):
        raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
    return result


@router.post("/unlock", response_model=AgentStatusResponse)
async def unlock_agent(request: Request, body: AgentLockRequest):
    coordinator = get_coordinator(request)
    result = coordinator.unlock_agent(body.agent_name)
    if not result.get("success", False):
        raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
    return result


@router.post("/set-action", response_model=AgentStatusResponse)
async def set_manual_action(request: Request, body: AgentActionRequest):
    coordinator = get_coordinator(request)
    result = coordinator.set_manual_action(body.agent_name, body.action)
    if not result.get("success", False):
        raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
    return result


@router.post("/simulate", response_model=SemiAutoSimulationResponse)
async def run_semi_auto_simulation(request: Request, body: SemiAutoSimulationRequest):
    coordinator = get_coordinator(request)
    steps = coordinator.run_semi_auto_episode(max_steps=body.max_steps)
    status = coordinator.get_status()
    return {
        "steps": steps,
        "operation_mode": status["operation_mode"]
    }


@router.get("/telemetry-history")
async def get_telemetry_history(request: Request, limit: int = 100):
    coordinator = get_coordinator(request)
    return coordinator.get_telemetry_history(limit=limit)


@router.post("/telemetry")
async def set_external_telemetry(request: Request, telemetry: Dict[str, Any]):
    coordinator = get_coordinator(request)
    result = coordinator.set_external_telemetry(telemetry)
    return result


@router.post("/hybrid-actions")
async def get_hybrid_actions(request: Request, observations: Dict[str, List[float]]):
    coordinator = get_coordinator(request)
    import numpy as np
    obs_dict = {k: np.array(v, dtype=np.float32) for k, v in observations.items()}
    actions = coordinator.get_hybrid_actions(obs_dict, deterministic=True)
    return {
        "actions": {k: v.tolist() for k, v in actions.items()},
        "control_sources": coordinator._get_control_sources()
    }
