from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from typing import List, Dict, Any
import json
import asyncio
import numpy as np

from ..schemas import StorageStatusResponse, MetricsQueryRequest
from ..storage import InfluxDBStorage, MinIOStorage
from ..services import TrainingService
from ..environment import MicrogridEnv

router = APIRouter(prefix="/system", tags=["System"])

influxdb_store = InfluxDBStorage()
minio_store = MinIOStorage()
training_service = TrainingService()


@router.get("/status", response_model=StorageStatusResponse)
async def get_storage_status():
    influx_connected = influxdb_store._connected if influxdb_store.client else False
    if not influx_connected:
        influx_connected = influxdb_store.connect()
    minio_connected = minio_store._connected if minio_store.client else False
    if not minio_connected:
        minio_connected = minio_store.connect()
    return StorageStatusResponse(
        influxdb_connected=influx_connected,
        minio_connected=minio_connected
    )


@router.post("/metrics/query")
async def query_metrics(request: MetricsQueryRequest):
    if not influxdb_store._connected:
        if not influxdb_store.connect():
            raise HTTPException(status_code=503, detail="InfluxDB unavailable")
    results = influxdb_store.query_recent_metrics(
        measurement=request.measurement,
        field=request.field,
        minutes=request.minutes
    )
    return {"results": results}


@router.get("/agents")
async def get_agent_info():
    return {
        "agents": MicrogridEnv.AGENT_NAMES,
        "observation_dim": 10,
        "action_dim": 1,
        "action_ranges": {
            "pv": {"min": 0.0, "max": 1.0, "description": "PV output factor"},
            "bess": {"min": -1.0, "max": 1.0, "description": "Charge/discharge rate"},
            "diesel": {"min": 0.0, "max": 1.0, "description": "Diesel output factor"},
            "flex_load": {"min": 0.0, "max": 1.0, "description": "Flexible load factor"}
        }
    }


@router.get("/topology")
async def get_grid_topology():
    return {
        "nodes": [
            {"id": "pv", "type": "pv", "label": "光伏", "position": [3, 2, 0], "color": "#FFD700"},
            {"id": "bess", "type": "bess", "label": "储能", "position": [-3, 2, 0], "color": "#00CED1"},
            {"id": "diesel", "type": "diesel", "label": "柴油发电机", "position": [3, -2, 0], "color": "#808080"},
            {"id": "flex_load", "type": "load", "label": "柔性负荷", "position": [-3, -2, 0], "color": "#FF6347"},
            {"id": "grid", "type": "grid", "label": "大电网", "position": [0, 3.5, 0], "color": "#4169E1"},
            {"id": "bus", "type": "bus", "label": "母线", "position": [0, 0, 0], "color": "#32CD32"}
        ],
        "lines": [
            {"id": "l1", "from": "pv", "to": "bus"},
            {"id": "l2", "from": "bess", "to": "bus"},
            {"id": "l3", "from": "diesel", "to": "bus"},
            {"id": "l4", "from": "bus", "to": "flex_load"},
            {"id": "l5", "from": "bus", "to": "grid"}
        ]
    }


class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: Dict[str, Any]):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                pass


manager = ConnectionManager()


@router.websocket("/ws/realtime")
async def realtime_stream(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        if not training_service.env:
            training_service.initialize(use_storage=False)
        env = MicrogridEnv(max_steps=240)
        observations, info = env.reset()
        step_count = 0
        while True:
            actions, _, _ = training_service.mappo.select_actions(observations, deterministic=True)
            observations, rewards, terminated, truncated, info = env.step(actions)
            step_count += 1

            data = {
                "step": step_count,
                "power_flow": info.get("power_flow"),
                "rewards": rewards,
                "voltage": info.get("voltage_pu"),
                "soc": info.get("soc"),
                "price": info.get("electricity_price"),
                "solar": info.get("solar_irradiance")
            }
            await websocket.send_json(data)
            await asyncio.sleep(0.1)

            if terminated or truncated or step_count >= 240:
                observations, info = env.reset()
                step_count = 0
    except WebSocketDisconnect:
        manager.disconnect(websocket)
