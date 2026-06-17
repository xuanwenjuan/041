from fastapi import APIRouter, HTTPException, UploadFile, File
from typing import List

from ..schemas import ModelInfo, ModelListResponse, LoadModelRequest
from ..storage import MinIOStorage
from ..services import TrainingService
from ..environment import MicrogridEnv

router = APIRouter(prefix="/models", tags=["Models"])

minio_store = MinIOStorage()
training_service = TrainingService()


def _ensure_connection():
    if not minio_store._connected:
        if not minio_store.connect():
            raise HTTPException(status_code=503, detail="MinIO service unavailable")


@router.get("", response_model=ModelListResponse)
async def list_models(prefix: str = ""):
    _ensure_connection()
    models = minio_store.list_models(prefix=prefix)
    return ModelListResponse(models=[ModelInfo(**m) for m in models])


@router.get("/runs")
async def list_model_runs():
    _ensure_connection()
    all_models = minio_store.list_models()
    runs = {}
    for m in all_models:
        parts = m["name"].split("/")
        if len(parts) >= 2:
            run_id = parts[0]
            if run_id not in runs:
                runs[run_id] = []
            runs[run_id].append(m)
    return {"runs": list(runs.keys()), "models_by_run": runs}


@router.post("/load")
async def load_model(request: LoadModelRequest):
    if not training_service.mappo:
        training_service.initialize(use_storage=False)
    _ensure_connection()
    success = training_service.load_models_from_minio(request.run_id, request.episode)
    if not success:
        raise HTTPException(status_code=404, detail=f"Model not found for run {request.run_id} episode {request.episode}")
    return {"status": "success", "run_id": request.run_id, "episode": request.episode}


@router.post("/upload")
async def upload_model(file: UploadFile = File(...), object_name: str = None):
    _ensure_connection()
    content = await file.read()
    name = object_name or file.filename
    success = minio_store.upload_model_bytes(name, content)
    if not success:
        raise HTTPException(status_code=500, detail="Upload failed")
    return {"status": "success", "object_name": name, "size": len(content)}


@router.delete("/{object_name:path}")
async def delete_model(object_name: str):
    _ensure_connection()
    success = minio_store.delete_model(object_name)
    if not success:
        raise HTTPException(status_code=404, detail=f"Model {object_name} not found")
    return {"status": "success", "deleted": object_name}
