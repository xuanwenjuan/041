from fastapi import APIRouter, HTTPException
from typing import Dict, Any

from ..schemas import ShapleyRequest, ShapleyResponse
from ..services import ShapleyAnalyzer, TrainingService
from ..environment import MicrogridEnv
from ..algorithms import MAPPO

router = APIRouter(prefix="/shapley", tags=["Shapley Value Interpretability"])

shapley_analyzer = ShapleyAnalyzer()
training_service = TrainingService()


@router.post("/compute", response_model=ShapleyResponse)
async def compute_shapley_values(request: ShapleyRequest):
    if not training_service.mappo:
        training_service.initialize(use_storage=False)
    shapley_analyzer.mappo = training_service.mappo
    shapley_analyzer.env = MicrogridEnv(max_steps=24)

    result = shapley_analyzer.compute_shapley_values(n_episodes=request.n_episodes)
    return result


@router.post("/step-shapley")
async def compute_step_shapley(observations: Dict[str, list]):
    if not training_service.mappo:
        training_service.initialize(use_storage=False)
    import numpy as np
    obs_dict = {k: np.array(v, dtype=np.float32) for k, v in observations.items()}
    shapley_analyzer.mappo = training_service.mappo
    shapley_analyzer.env = MicrogridEnv(max_steps=24)
    result = shapley_analyzer.compute_step_shapley(obs_dict)
    return {"step_shapley": result}
