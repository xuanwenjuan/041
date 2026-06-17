from datetime import datetime, timezone
from typing import Dict, List, Any, Optional

from ..config import settings


class InfluxDBStorage:
    def __init__(self):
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
        self._SYNCHRONOUS = None

    def connect(self) -> bool:
        try:
            from influxdb_client import InfluxDBClient, Point, WritePrecision
            from influxdb_client.client.write_api import SYNCHRONOUS
            self._Point = Point
            self._WritePrecision = WritePrecision
            self._SYNCHRONOUS = SYNCHRONOUS
            self.client = InfluxDBClient(url=self.url, token=self.token, org=self.org)
            self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
            self.query_api = self.client.query_api()
            self._ensure_bucket()
            self._connected = True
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

    def write_training_metrics(self, episode: int, metrics: Dict[str, float]):
        if not self._connected:
            return
        try:
            point = self._Point("training_metrics").tag("type", "episode_reward")
            for key, value in metrics.items():
                point = point.field(key, float(value))
            point = point.field("episode", float(episode))
            point = point.time(datetime.now(timezone.utc), self._WritePrecision.NS)
            self.write_api.write(bucket=self.bucket, org=self.org, record=point)
        except Exception as e:
            print(f"Write training metrics failed: {e}")

    def write_step_metrics(self, episode: int, step: int, info: Dict[str, Any]):
        if not self._connected:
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
            self.write_api.write(bucket=self.bucket, org=self.org, record=point)
        except Exception as e:
            print(f"Write step metrics failed: {e}")

    def write_update_metrics(self, episode: int, update_idx: int, update_metrics: Dict[str, float]):
        if not self._connected:
            return
        try:
            point = self._Point("update_metrics").tag("episode", str(episode))
            for key, value in update_metrics.items():
                point = point.field(key, float(value))
            point = point.field("update_idx", float(update_idx))
            point = point.time(datetime.now(timezone.utc), self._WritePrecision.NS)
            self.write_api.write(bucket=self.bucket, org=self.org, record=point)
        except Exception as e:
            print(f"Write update metrics failed: {e}")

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

    def close(self):
        if self.client:
            self.client.close()
            self._connected = False
