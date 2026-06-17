import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0")
    APP_PORT: int = int(os.getenv("APP_PORT", "8000"))

    INFLUXDB_URL: str = os.getenv("INFLUXDB_URL", "http://localhost:8086")
    INFLUXDB_TOKEN: str = os.getenv("INFLUXDB_TOKEN", "microgrid-token")
    INFLUXDB_ORG: str = os.getenv("INFLUXDB_ORG", "microgrid-org")
    INFLUXDB_BUCKET: str = os.getenv("INFLUXDB_BUCKET", "microgrid-training")

    MINIO_ENDPOINT: str = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    MINIO_ACCESS_KEY: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    MINIO_SECRET_KEY: str = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    MINIO_BUCKET: str = os.getenv("MINIO_BUCKET", "microgrid-models")
    MINIO_SECURE: bool = os.getenv("MINIO_SECURE", "False").lower() == "true"

    MYSQL_HOST: str = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_PORT: int = int(os.getenv("MYSQL_PORT", "3306"))
    MYSQL_USER: str = os.getenv("MYSQL_USER", "microgrid")
    MYSQL_PASSWORD: str = os.getenv("MYSQL_PASSWORD", "microgrid123")
    MYSQL_DATABASE: str = os.getenv("MYSQL_DATABASE", "microgrid_scada")

    DEVICE: str = os.getenv("DEVICE", "cpu")
    SEED: int = int(os.getenv("SEED", "42"))
    TOTAL_EPISODES: int = int(os.getenv("TOTAL_EPISODES", "1000"))
    MAX_STEPS: int = int(os.getenv("MAX_STEPS", "24"))
    UPDATE_INTERVAL: int = int(os.getenv("UPDATE_INTERVAL", "2048"))
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "64"))
    PPO_EPOCHS: int = int(os.getenv("PPO_EPOCHS", "10"))
    GAMMA: float = float(os.getenv("GAMMA", "0.99"))
    GAE_LAMBDA: float = float(os.getenv("GAE_LAMBDA", "0.95"))
    CLIP_EPS: float = float(os.getenv("CLIP_EPS", "0.2"))
    ACTOR_LR: float = float(os.getenv("ACTOR_LR", "3e-4"))
    CRITIC_LR: float = float(os.getenv("CRITIC_LR", "3e-4"))
    ENTROPY_COEF: float = float(os.getenv("ENTROPY_COEF", "0.01"))
    VALUE_LOSS_COEF: float = float(os.getenv("VALUE_LOSS_COEF", "0.5"))

    FINETUNE_LR: float = float(os.getenv("FINETUNE_LR", "1e-5"))
    FINETUNE_EPOCHS: int = int(os.getenv("FINETUNE_EPOCHS", "5"))
    FINETUNE_CLIP_EPS: float = float(os.getenv("FINETUNE_CLIP_EPS", "0.1"))

    NOMINAL_FREQUENCY: float = 50.0
    FREQUENCY_DEADBAND: float = 0.2
    FREQUENCY_TOLERANCE: float = 0.5
    INERTIA_CONSTANT: float = 5.0
    DAMPING_COEFFICIENT: float = 2.0
    DROOP_COEFFICIENT: float = 0.05


settings = Settings()
