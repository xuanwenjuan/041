from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from .config import settings
from .routes import (
    training_router, inference_router, model_router, system_router,
    finetune_router, fault_router, shapley_router,
    coordinator_router, comparison_router, ems_router
)
from .storage import InfluxDBStorage, MinIOStorage, SCADADataLoader


@asynccontextmanager
async def lifespan(app: FastAPI):
    influxdb = InfluxDBStorage()
    minio = MinIOStorage()
    scada = SCADADataLoader()
    influxdb.connect()
    minio.connect()
    scada.connect()
    app.state.influxdb = influxdb
    app.state.minio = minio
    app.state.scada = scada
    yield
    influxdb.close()
    scada.close()


app = FastAPI(
    title="Microgrid MARL Digital Twin Platform",
    description="基于多智能体强化学习的微电网调度数字孪生平台",
    version="3.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(training_router)
app.include_router(inference_router)
app.include_router(model_router)
app.include_router(system_router)
app.include_router(finetune_router)
app.include_router(fault_router)
app.include_router(shapley_router)
app.include_router(coordinator_router)
app.include_router(comparison_router)
app.include_router(ems_router)


@app.get("/")
async def root():
    return {
        "name": "Microgrid MARL Digital Twin Platform",
        "version": "3.0.0",
        "status": "running",
        "endpoints": {
            "training": "/training",
            "inference": "/inference",
            "models": "/models",
            "system": "/system",
            "finetune": "/finetune",
            "fault": "/fault",
            "shapley": "/shapley",
            "coordinator": "/coordinator",
            "comparison": "/comparison",
            "ems": "/ems",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
