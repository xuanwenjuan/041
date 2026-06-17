from .training_routes import router as training_router
from .inference_routes import router as inference_router
from .model_routes import router as model_router
from .system_routes import router as system_router
from .finetune_routes import router as finetune_router
from .fault_routes import router as fault_router
from .shapley_routes import router as shapley_router
from .coordinator_routes import router as coordinator_router
from .comparison_routes import router as comparison_router
from .ems_routes import router as ems_router

__all__ = [
    "training_router", "inference_router", "model_router", "system_router",
    "finetune_router", "fault_router", "shapley_router",
    "coordinator_router", "comparison_router", "ems_router"
]
