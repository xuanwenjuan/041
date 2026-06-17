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
    mysql_connected: bool = False


class MetricsQueryRequest(BaseModel):
    measurement: str
    field: str
    minutes: int = Field(default=5, ge=1, le=1440)


class FineTuneRequest(BaseModel):
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    data_limit: int = Field(default=500, ge=10, le=10000)
    finetune_epochs: int = Field(default=5, ge=1, le=50)
    learning_rate: float = Field(default=1e-5, gt=0, le=1e-2)
    clip_eps: float = Field(default=0.1, gt=0, le=0.5)


class FineTuneResponse(BaseModel):
    status: str
    scada_samples_used: int
    finetune_epochs: int
    learning_rate: float
    clip_eps: float
    sim_reward_before: float
    sim_reward_after: float
    history: List[Dict[str, float]]
    policy_shift: Dict[str, float]


class FaultInjectRequest(BaseModel):
    line_id: str


class FaultRestoreRequest(BaseModel):
    line_id: str


class FaultInjectResponse(BaseModel):
    status: str
    line_id: str
    affected_agent: str
    initial_imbalance_kw: float
    frequency_nadir: float
    frequency_peak: float
    transient_steps: List[Dict[str, Any]]


class FaultStatusResponse(BaseModel):
    disconnected_lines: List[str]
    current_frequency: float
    is_stable: bool


class ShapleyRequest(BaseModel):
    n_episodes: int = Field(default=3, ge=1, le=20)


class ShapleyResponse(BaseModel):
    shapley_values: Dict[str, float]
    shapley_percentages: Dict[str, float]
    total_contribution: float
    n_episodes: int
    agent_details: Dict[str, Dict[str, Any]]
    interpretation: str


class SCADADataSummary(BaseModel):
    connected: bool
    record_count: Optional[int] = None
    time_range: Optional[Dict[str, str]] = None
    error: Optional[str] = None
