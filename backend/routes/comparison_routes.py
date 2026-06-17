from fastapi import APIRouter, Request, HTTPException
from typing import List, Dict, Any

from ..schemas import (
    ComparisonRequest, ComparisonResponse, ComparisonStatusResponse,
    BaselineInfoResponse
)
from ..services import StrategyComparisonEngine

router = APIRouter(prefix="/comparison", tags=["Strategy Comparison"])


def get_engine(request: Request) -> StrategyComparisonEngine:
    if not hasattr(request.app.state, "comparison_engine"):
        request.app.state.comparison_engine = StrategyComparisonEngine()
    return request.app.state.comparison_engine


@router.get("/baselines", response_model=List[BaselineInfoResponse])
async def get_available_baselines(request: Request):
    engine = get_engine(request)
    return engine.get_available_baselines()


@router.post("/run", response_model=ComparisonResponse)
async def run_comparison(request: Request, body: ComparisonRequest):
    engine = get_engine(request)
    try:
        result = engine.run_comparison(
            max_steps=body.max_steps,
            baseline_type=body.baseline_type,
            seed=body.seed,
            realtime=body.realtime
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/start-async")
async def start_comparison_async(request: Request, body: ComparisonRequest):
    engine = get_engine(request)
    success = engine.start_comparison_async(
        max_steps=body.max_steps,
        baseline_type=body.baseline_type,
        seed=body.seed
    )
    if not success:
        raise HTTPException(status_code=409, detail="Comparison already running")
    return {"status": "started", "baseline_type": body.baseline_type}


@router.get("/status", response_model=ComparisonStatusResponse)
async def get_comparison_status(request: Request):
    engine = get_engine(request)
    return engine.get_comparison_status()
