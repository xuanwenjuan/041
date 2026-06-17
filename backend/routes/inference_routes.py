from fastapi import APIRouter, HTTPException
import numpy as np
from typing import Dict, Any

from ..schemas import ActionRequest, ActionResponse, PowerFlowResponse
from ..services import TrainingService
from ..environment import MicrogridEnv

router = APIRouter(prefix="/inference", tags=["Inference"])

training_service = TrainingService()


@router.post("/actions", response_model=ActionResponse)
async def get_actions(request: ActionRequest):
    if not training_service.mappo:
        if not training_service.initialize(use_storage=False):
            raise HTTPException(status_code=500, detail="Failed to initialize")
    observations = {k: np.array(v, dtype=np.float32) for k, v in request.observations.items()}
    result = training_service.run_inference(observations, deterministic=request.deterministic)
    return result


@router.get("/powerflow", response_model=PowerFlowResponse)
async def get_power_flow(step: int = 0):
    if not training_service.env:
        if not training_service.initialize(use_storage=False):
            raise HTTPException(status_code=500, detail="Failed to initialize")
    observations, info = training_service.env.reset()
    actions, _, _ = training_service.mappo.select_actions(observations, deterministic=True)
    for _ in range(step):
        observations, rewards, terminated, truncated, info = training_service.env.step(actions)
        actions, _, _ = training_service.mappo.select_actions(observations, deterministic=True)
        if terminated or truncated:
            break
    power_flow = info.get("power_flow", {"nodes": [], "lines": []})
    return PowerFlowResponse(
        nodes=power_flow["nodes"],
        lines=power_flow["lines"],
        step=info.get("step", 0),
        reward=0.0
    )


@router.get("/environment/reset")
async def reset_environment():
    if not training_service.env:
        training_service.initialize(use_storage=False)
    observations, info = training_service.env.reset()
    return {
        "observations": {k: v.tolist() for k, v in observations.items()},
        "info": info
    }


@router.post("/environment/step")
async def step_environment(actions: Dict[str, list]):
    if not training_service.env:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /environment/reset first.")
    action_dict = {k: np.array(v, dtype=np.float32) for k, v in actions.items()}
    observations, rewards, terminated, truncated, info = training_service.env.step(action_dict)
    return {
        "observations": {k: v.tolist() for k, v in observations.items()},
        "rewards": rewards,
        "terminated": terminated,
        "truncated": truncated,
        "info": info
    }
