from fastapi import APIRouter, Request, HTTPException, status
from typing import List, Dict, Any

from ..schemas import (
    EMSTelemetryRequest, EMSSetpointsRequest, EMSResponse,
    EMSStatusResponse
)
from ..services import EMSAdapter

router = APIRouter(prefix="/ems", tags=["EMS Integration"])


def get_ems(request: Request) -> EMSAdapter:
    if not hasattr(request.app.state, "ems_adapter"):
        request.app.state.ems_adapter = EMSAdapter()
    return request.app.state.ems_adapter


@router.post("/telemetry", response_model=EMSResponse, status_code=status.HTTP_202_ACCEPTED)
async def receive_telemetry(request: Request, telemetry: EMSTelemetryRequest):
    ems = get_ems(request)
    telemetry_dict = telemetry.model_dump(exclude_none=True)
    result = ems.receive_telemetry(telemetry_dict)
    return result


@router.post("/setpoints", response_model=EMSResponse, status_code=status.HTTP_202_ACCEPTED)
async def receive_setpoints(request: Request, setpoints: EMSSetpointsRequest):
    ems = get_ems(request)
    setpoints_dict = setpoints.model_dump(exclude_none=True)
    result = ems.receive_setpoints(setpoints_dict)
    return result


@router.get("/status", response_model=EMSStatusResponse)
async def get_ems_status(request: Request):
    ems = get_ems(request)
    return ems.get_status()


@router.get("/telemetry/latest")
async def get_latest_telemetry(request: Request):
    ems = get_ems(request)
    latest = ems.get_latest_telemetry()
    if not latest:
        return {"available": False, "telemetry": None}
    return {"available": True, "telemetry": latest}


@router.get("/telemetry/history")
async def get_telemetry_history(request: Request, limit: int = 100):
    ems = get_ems(request)
    if limit > 1000:
        limit = 1000
    return {"limit": limit, "telemetry": ems.get_telemetry_history(limit=limit)}


@router.get("/setpoints/history")
async def get_setpoints_history(request: Request, limit: int = 100):
    ems = get_ems(request)
    if limit > 1000:
        limit = 1000
    return {"limit": limit, "setpoints": ems.get_setpoints_history(limit=limit)}


@router.get("/observations")
async def get_observations(request: Request):
    ems = get_ems(request)
    from ..environment import MicrogridEnv
    agent_names = MicrogridEnv.AGENT_NAMES
    obs = ems.extract_observations(agent_names=agent_names, obs_dim=10)
    if obs is None:
        raise HTTPException(status_code=404, detail="No telemetry data available")
    return {
        "observations": {k: v.tolist() for k, v in obs.items()}
    }
