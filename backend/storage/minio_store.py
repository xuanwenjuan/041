import io
import os
from typing import Dict, List, Optional, Any
from datetime import datetime

from ..config import settings


class MinIOStorage:
    def __init__(self):
        self.endpoint = settings.MINIO_ENDPOINT
        self.access_key = settings.MINIO_ACCESS_KEY
        self.secret_key = settings.MINIO_SECRET_KEY
        self.bucket = settings.MINIO_BUCKET
        self.secure = settings.MINIO_SECURE
        self.client = None
        self._connected = False
        self._S3Error = None

    def connect(self) -> bool:
        try:
            from minio import Minio
            from minio.error import S3Error
            self._S3Error = S3Error
            self.client = Minio(
                self.endpoint,
                access_key=self.access_key,
                secret_key=self.secret_key,
                secure=self.secure
            )
            self._ensure_bucket()
            self._connected = True
            return True
        except Exception as e:
            print(f"MinIO connection failed: {e}")
            self._connected = False
            return False

    def _ensure_bucket(self):
        try:
            if not self.client.bucket_exists(self.bucket):
                self.client.make_bucket(self.bucket)
        except Exception as e:
            print(f"Bucket creation warning: {e}")

    def upload_model_bytes(self, filename: str, data: bytes, content_type: str = "application/octet-stream") -> bool:
        if not self._connected:
            return False
        try:
            data_stream = io.BytesIO(data)
            data_size = len(data)
            self.client.put_object(
                bucket_name=self.bucket,
                object_name=filename,
                data=data_stream,
                length=data_size,
                content_type=content_type
            )
            return True
        except Exception as e:
            print(f"Upload model failed: {e}")
            return False

    def upload_model_file(self, file_path: str, object_name: Optional[str] = None) -> bool:
        if not self._connected or not os.path.exists(file_path):
            return False
        try:
            name = object_name or os.path.basename(file_path)
            self.client.fput_object(self.bucket, name, file_path)
            return True
        except Exception as e:
            print(f"Upload model file failed: {e}")
            return False

    def download_model_bytes(self, object_name: str) -> Optional[bytes]:
        if not self._connected:
            return None
        try:
            response = self.client.get_object(self.bucket, object_name)
            data = response.read()
            response.close()
            response.release_conn()
            return data
        except Exception as e:
            print(f"Download model failed: {e}")
            return None

    def download_model_file(self, object_name: str, save_path: str) -> bool:
        if not self._connected:
            return False
        try:
            self.client.fget_object(self.bucket, object_name, save_path)
            return True
        except Exception as e:
            print(f"Download model file failed: {e}")
            return False

    def list_models(self, prefix: str = "") -> List[Dict[str, Any]]:
        if not self._connected:
            return []
        try:
            models = []
            objects = self.client.list_objects(self.bucket, prefix=prefix, recursive=True)
            for obj in objects:
                models.append({
                    "name": obj.object_name,
                    "size": obj.size,
                    "last_modified": obj.last_modified.isoformat() if obj.last_modified else None,
                    "etag": obj.etag
                })
            return sorted(models, key=lambda x: x.get("last_modified", ""), reverse=True)
        except Exception as e:
            print(f"List models failed: {e}")
            return []

    def delete_model(self, object_name: str) -> bool:
        if not self._connected:
            return False
        try:
            self.client.remove_object(self.bucket, object_name)
            return True
        except Exception as e:
            print(f"Delete model failed: {e}")
            return False

    def upload_all_models(self, model_bytes_dict: Dict[str, bytes], run_id: str = None) -> List[str]:
        uploaded = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = run_id or f"run_{timestamp}"
        for filename, data in model_bytes_dict.items():
            full_name = f"{prefix}/{filename}"
            if self.upload_model_bytes(full_name, data):
                uploaded.append(full_name)
        return uploaded
