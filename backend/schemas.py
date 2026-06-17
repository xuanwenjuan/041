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


class AgentLockRequest(BaseModel):
    agent_name: str = Field(..., pattern=r'^(pv|bess|diesel|flex_load)$')
    manual_action: Optional[List[float]] = None


class AgentActionRequest(BaseModel):
    agent_name: str = Field(..., pattern=r'^(pv|bess|diesel|flex_load)$')
    action: List[float]


class AgentStatusResponse(BaseModel):
    success: bool
    agent: Optional[str] = None
    locked: Optional[bool] = None
    manual_action: Optional[List[float]] = None
    error: Optional[str] = None


class CoordinatorStatusResponse(BaseModel):
    operation_mode: str
    locked_agents: Dict[str, Dict[str, Any]]


class SemiAutoSimulationRequest(BaseModel):
    max_steps: int = Field(default=24, ge=1, le=1000)


class SemiAutoSimulationResponse(BaseModel):
    steps: List[Dict[str, Any]]
    operation_mode: str


class ComparisonRequest(BaseModel):
    max_steps: int = Field(default=48, ge=1, le=500)
    baseline_type: str = Field(default="equal_increment",
                              pattern=r'^(equal_increment|pid|rule_based)$')
    seed: int = Field(default=42, ge=0)
    realtime: bool = False


class ComparisonResponse(BaseModel):
    baseline_type: str
    max_steps: int
    seed: int
    marl: Dict[str, Any]
    baseline: Dict[str, Any]
    comparison: Dict[str, Any]
    cumulative_rewards: Dict[str, List[float]]
    step_rewards: Dict[str, List[float]]


class ComparisonStatusResponse(BaseModel):
    running: bool
    has_result: bool
    last_result: Optional[Dict[str, Any]] = None


class BaselineInfoResponse(BaseModel):
    id: str
    name: str
    description: str


class EMSStatusResponse(BaseModel):
    ems_connected: bool
    connection_status: str
    last_heartbeat: Optional[float]
    last_update: Optional[float]
    telemetry_count: int
    setpoints_count: int
    control_mode: str


class EMSTelemetryRequest(BaseModel):
    timestamp: Optional[float] = None
    solar_irradiance: Optional[float] = None
    total_load: Optional[float] = None
    electricity_price: Optional[float] = None
    bess_soc: Optional[float] = None
    voltage_pu: Optional[float] = None
    frequency: Optional[float] = None
    hour_of_day: Optional[int] = None
    step_of_day: Optional[int] = None
    pv_rated: Optional[float] = None
    bess_capacity: Optional[float] = None
    diesel_rated: Optional[float] = None
    flex_load_base: Optional[float] = None
    line_flows: Optional[Dict[str, float]] = None
    node_voltages: Optional[Dict[str, float]] = None

    class Config:
        extra = "allow"


class EMSSetpointsRequest(BaseModel):
    timestamp: Optional[float] = None
    pv_setpoint_kw: Optional[float] = None
    bess_setpoint_kw: Optional[float] = None
    diesel_setpoint_kw: Optional[float] = None
    flex_load_setpoint_kw: Optional[float] = None
    grid_exchange_limit_kw: Optional[float] = None

    class Config:
        extra = "allow"


class EMSResponse(BaseModel):
    status: str
    timestamp: Optional[float] = None
    fields_count: Optional[int] = None
    fields_received: Optional[List[str]] = None
    setpoints: Optional[Dict[str, Any]] = None

