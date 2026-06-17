from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any


class ActionRequest(BaseModel):
    observations: Dict[str, List[float]]
    deterministic: bool = True


class ActionResponse(BaseModel):
    actions: Dict[str, List[float]]
    values: Dict[str, List[float]]


class TrainingStartRequest(BaseModel):
    total_episodes: int = Field(default=1000, ge=1, le=100000)
    save_interval: int = Field(default=100, ge=10, le=1000)
    use_storage: bool = True


class TrainingStatusResponse(BaseModel):
    is_training: bool
    is_paused: bool
    current_episode: int
    current_step: int
    run_id: Optional[str]
    history_length: int
    recent_rewards: List[float]


class SimulationRequest(BaseModel):
    max_steps: int = Field(default=24, ge=1, le=1000)
    use_trained_model: bool = True


class SimulationResponse(BaseModel):
    steps: List[Dict[str, Any]]


class ModelInfo(BaseModel):
    name: str
    size: int
    last_modified: Optional[str]
    etag: Optional[str]


class ModelListResponse(BaseModel):
    models: List[ModelInfo]


class LoadModelRequest(BaseModel):
    run_id: str
    episode: int


class PowerFlowNode(BaseModel):
    id: str
    type: str
    power: float
    voltage: float
    soc: Optional[float] = None


class PowerFlowLine(BaseModel):
    id: str
    from_node: str = Field(alias="from")
    to_node: str = Field(alias="to")
    power: float

    class Config:
        populate_by_name = True


class PowerFlowResponse(BaseModel):
    nodes: List[PowerFlowNode]
    lines: List[PowerFlowLine]
    step: int
    reward: float = 0.0


class StorageStatusResponse(BaseModel):
    influxdb_connected: bool
    minio_connected: bool


class MetricsQueryRequest(BaseModel):
    measurement: str
    field: str
    minutes: int = Field(default=5, ge=1, le=1440)
