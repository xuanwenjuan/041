from fastapi import APIRouter, HTTPException
from typing import Dict, Any

from ..schemas import FineTuneRequest, FineTuneResponse, SCADADataSummary
from ..services import SimToRealFineTuner, TrainingService
from ..storage import SCADADataLoader
from ..environment import MicrogridEnv
from ..algorithms import MAPPO

router = APIRouter(prefix="/finetune", tags=["Sim-to-Real Fine-tuning"])

scada_loader = SCADADataLoader()
fine_tuner = SimToRealFineTuner()
training_service = TrainingService()


@router.get("/scada/summary", response_model=SCADADataSummary)
async def get_scada_summary():
    return scada_loader.get_data_summary()


@router.get("/scada/data")
async def get_scada_data(start_time: str = None, end_time: str = None, limit: int = 100):
    data = scada_loader.load_data(start_time, end_time, limit)
    return {"data": data, "count": len(data)}


@router.post("/execute", response_model=FineTuneResponse)
async def execute_fine_tune(request: FineTuneRequest):
    if not training_service.mappo:
        training_service.initialize(use_storage=False)
    fine_tuner.mappo = training_service.mappo
    result = fine_tuner.fine_tune(
        start_time=request.start_time,
        end_time=request.end_time,
        data_limit=request.data_limit,
        finetune_epochs=request.finetune_epochs,
        learning_rate=request.learning_rate,
        clip_eps=request.clip_eps
    )
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("message", "Fine-tune failed"))
    return result


@router.post("/restore")
async def restore_original_policy():
    success = fine_tuner.restore_original()
    if not success:
        raise HTTPException(status_code=400, detail="No original policy to restore")
    return {"status": "restored", "message": "Original policy restored successfully"}


@router.get("/history")
async def get_finetune_history():
    return {"history": fine_tuner.finetune_history}
