from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from .config import settings
from .routes import training_router, inference_router, model_router, system_router
from .storage import InfluxDBStorage, MinIOStorage


@asynccontextmanager
async def lifespan(app: FastAPI):
    influxdb = InfluxDBStorage()
    minio = MinIOStorage()
    influxdb.connect()
    minio.connect()
    app.state.influxdb = influxdb
    app.state.minio = minio
    yield
    influxdb.close()


app = FastAPI(
    title="Microgrid MARL Digital Twin Platform",
    description="基于多智能体强化学习的微电网调度数字孪生平台",
    version="1.0.0",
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


@app.get("/")
async def root():
    return {
        "name": "Microgrid MARL Digital Twin Platform",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "training": "/training",
            "inference": "/inference",
            "models": "/models",
            "system": "/system",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
