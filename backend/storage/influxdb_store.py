from datetime import datetime, timezone
from typing import Dict, List, Any, Optional
from collections import deque
import threading
import time

from ..config import settings


class InfluxDBStorage:
    def __init__(self, flush_interval: float = 10.0, batch_size: int = 500):
        self.url = settings.INFLUXDB_URL
        self.token = settings.INFLUXDB_TOKEN
        self.org = settings.INFLUXDB_ORG
        self.bucket = settings.INFLUXDB_BUCKET
        self.client = None
        self.write_api = None
        self.query_api = None
        self._connected = False
        self._Point = None
        self._WritePrecision = None
        self._WriteOptions = None
        self._ASYNCHRONOUS = None

        self._buffer: deque = deque(maxlen=50000)
        self._buffer_lock = threading.Lock()
        self._flush_interval = flush_interval
        self._batch_size = batch_size
        self._flush_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_flush_time = 0.0
        self._total_written = 0
        self._total_dropped = 0

    def connect(self) -> bool:
        try:
            from influxdb_client import InfluxDBClient, Point, WritePrecision
            from influxdb_client.client.write_api import SYNCHRONOUS, ASYNCHRONOUS
            self._Point = Point
            self._WritePrecision = WritePrecision
            self._ASYNCHRONOUS = ASYNCHRONOUS
            self.client = InfluxDBClient(url=self.url, token=self.token, org=self.org)
            self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
            self.query_api = self.client.query_api()
            self._ensure_bucket()
            self._connected = True
            self._start_flush_thread()
            return True
        except Exception as e:
            print(f"InfluxDB connection failed: {e}")
            self._connected = False
            return False

    def _ensure_bucket(self):
        try:
            buckets_api = self.client.buckets_api()
            existing_bucket = buckets_api.find_bucket_by_name(self.bucket)
            if not existing_bucket:
                org_api = self.client.organizations_api()
                orgs = org_api.find_organizations()
                org_id = orgs[0].id if orgs else None
                if org_id:
                    buckets_api.create_bucket(bucket_name=self.bucket, org_id=org_id)
        except Exception as e:
            print(f"Bucket creation warning: {e}")

    def _start_flush_thread(self):
        if self._flush_thread and self._flush_thread.is_alive():
            return
        self._stop_event.clear()
        self._flush_thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._flush_thread.start()

    def _flush_loop(self):
        while not self._stop_event.is_set():
            try:
                self._stop_event.wait(self._flush_interval)
                if self._stop_event.is_set():
                    break
                self._flush()
            except Exception as e:
                print(f"Flush thread error: {e}")
                time.sleep(1)

    def _enqueue_point(self, point):
        with self._buffer_lock:
            if len(self._buffer) >= self._buffer.maxlen - 1:
                self._total_dropped += 1
            self._buffer.append(point)
            if len(self._buffer) >= self._batch_size:
                current_buffer = list(self._buffer)
                self._buffer.clear()
            else:
                current_buffer = None

        if current_buffer is not None:
            self._write_batch(current_buffer)

    def _flush(self):
        with self._buffer_lock:
            if len(self._buffer) == 0:
                self._last_flush_time = time.time()
                return
            points = list(self._buffer)
            self._buffer.clear()

        if points:
            self._write_batch(points)

        self._last_flush_time = time.time()

    def _write_batch(self, points: List[Any]):
        if not self._connected or not self.write_api or not points:
            return 0
        try:
            self.write_api.write(bucket=self.bucket, org=self.org, record=points)
            self._total_written += len(points)
            return len(points)
        except Exception as e:
            print(f"Batch write failed ({len(points)} points): {e}")
            return 0

    def write_training_metrics(self, episode: int, metrics: Dict[str, float]):
        if not self._Point:
            return
        try:
            point = self._Point("training_metrics").tag("type", "episode_reward")
            for key, value in metrics.items():
                point = point.field(key, float(value))
            point = point.field("episode", float(episode))
            point = point.time(datetime.now(timezone.utc), self._WritePrecision.NS)
            self._enqueue_point(point)
        except Exception as e:
            print(f"Enqueue training metrics failed: {e}")

    def write_step_metrics(self, episode: int, step: int, info: Dict[str, Any]):
        if not self._Point:
            return
        try:
            point = (
                self._Point("environment_state")
                .tag("episode", str(episode))
                .tag("step", str(step))
                .field("pv_output", float(info.get("pv_output", 0.0)))
                .field("bess_power", float(info.get("bess_power", 0.0)))
                .field("diesel_output", float(info.get("diesel_output", 0.0)))
                .field("flex_load", float(info.get("flex_load", 0.0)))
                .field("total_load", float(info.get("total_load", 0.0)))
                .field("grid_power", float(info.get("grid_power", 0.0)))
                .field("voltage_pu", float(info.get("voltage_pu", 1.0)))
                .field("electricity_price", float(info.get("electricity_price", 1.0)))
                .field("solar_irradiance", float(info.get("solar_irradiance", 0.0)))
                .field("soc", float(info.get("soc", 0.5)))
                .field("cost", float(info.get("cost", 0.0)))
                .field("emission", float(info.get("emission", 0.0)))
                .time(datetime.now(timezone.utc), self._WritePrecision.NS)
            )
            self._enqueue_point(point)
        except Exception as e:
            print(f"Enqueue step metrics failed: {e}")

    def write_update_metrics(self, episode: int, update_idx: int, update_metrics: Dict[str, float]):
        if not self._Point:
            return
        try:
            point = self._Point("update_metrics").tag("episode", str(episode))
            for key, value in update_metrics.items():
                if isinstance(value, (int, float)):
                    point = point.field(key, float(value))
            point = point.field("update_idx", float(update_idx))
            point = point.time(datetime.now(timezone.utc), self._WritePrecision.NS)
            self._enqueue_point(point)
        except Exception as e:
            print(f"Enqueue update metrics failed: {e}")

    def query_recent_metrics(self, measurement: str, field: str, minutes: int = 5) -> List[Dict[str, Any]]:
        if not self._connected:
            return []
        try:
            flux_query = f'''
            from(bucket: "{self.bucket}")
                |> range(start: -{minutes}m)
                |> filter(fn: (r) => r._measurement == "{measurement}")
                |> filter(fn: (r) => r._field == "{field}")
                |> sort(columns: ["_time"])
            '''
            tables = self.query_api.query(flux_query)
            results = []
            for table in tables:
                for record in table.records:
                    results.append({
                        "time": record.get_time().isoformat(),
                        "value": record.get_value(),
                        "field": record.get_field()
                    })
            return results
        except Exception as e:
            print(f"Query metrics failed: {e}")
            return []

    def flush_now(self) -> int:
        count = 0
        if self._connected:
            self._flush()
            with self._buffer_lock:
                count = self._total_written
        return count

    def get_buffer_stats(self) -> Dict[str, Any]:
        with self._buffer_lock:
            return {
                "buffer_size": len(self._buffer),
                "buffer_max": self._buffer.maxlen,
                "total_written": self._total_written,
                "total_dropped": self._total_dropped,
                "last_flush": self._last_flush_time,
                "flush_interval": self._flush_interval,
                "batch_size": self._batch_size,
                "connected": self._connected
            }

    def close(self):
        self._stop_event.set()
        if self._flush_thread and self._flush_thread.is_alive():
            self._flush_thread.join(timeout=5.0)
        self._flush()
        if self.client:
            self.client.close()
            self._connected = False
