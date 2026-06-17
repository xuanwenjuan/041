from fastapi import APIRouter, HTTPException
from typing import Dict, Any

from ..schemas import (
    TrainingStartRequest, TrainingStatusResponse,
    SimulationRequest, SimulationResponse
)
from ..services import TrainingService

router = APIRouter(prefix="/training", tags=["Training"])

training_service = TrainingService()


@router.post("/start", response_model=TrainingStatusResponse)
async def start_training(request: TrainingStartRequest):
    if not training_service.env or not training_service.mappo:
        if not training_service.initialize(use_storage=request.use_storage):
            raise HTTPException(status_code=500, detail="Failed to initialize training service")
    success = training_service.start_training(
        total_episodes=request.total_episodes,
        save_interval=request.save_interval
    )
    if not success:
        raise HTTPException(status_code=400, detail="Training is already running")
    return training_service.get_status()


@router.post("/pause", response_model=TrainingStatusResponse)
async def pause_training():
    if not training_service.is_training:
        raise HTTPException(status_code=400, detail="No training is running")
    training_service.pause_training()
    return training_service.get_status()


@router.post("/resume", response_model=TrainingStatusResponse)
async def resume_training():
    if not training_service.is_training:
        raise HTTPException(status_code=400, detail="No training is running")
    training_service.resume_training()
    return training_service.get_status()


@router.post("/stop", response_model=TrainingStatusResponse)
async def stop_training():
    training_service.stop_training()
    return training_service.get_status()


@router.get("/status", response_model=TrainingStatusResponse)
async def get_training_status():
    return training_service.get_status()


@router.post("/simulate", response_model=SimulationResponse)
async def run_simulation(request: SimulationRequest):
    if not training_service.env or not training_service.mappo:
        if not training_service.initialize(use_storage=False):
            raise HTTPException(status_code=500, detail="Failed to initialize training service")
    history = training_service.simulate_episode(max_steps=request.max_steps)
    return SimulationResponse(steps=history)


@router.get("/history")
async def get_training_history(limit: int = 100):
    history = training_service.training_history[-limit:]
    return {"history": history}
