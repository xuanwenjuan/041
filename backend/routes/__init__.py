from .training_routes import router as training_router
from .inference_routes import router as inference_router
from .model_routes import router as model_router
from .system_routes import router as system_router

__all__ = ["training_router", "inference_router", "model_router", "system_router"]
